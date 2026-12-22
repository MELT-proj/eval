"""MCIF's own metrics (WER, COMET, BERTScore), as a post-hoc `inspect score` step.

``melteval/readers/mcif.py``'s own scorers (``chunked_asr``/``chunked_st``/
``audio_chat``) are fast, dependency-light approximations, deliberately: they
run inline during generation, in the same process as the model under test, and
nothing in that path should load a second neural model next to it (see
``melteval/rescore.py`` for the same argument about COMET/MetricX). This
module is the other half -- the exact metrics the MCIF paper reports, computed
**after** generation, from a finished ``.eval`` log, by calling straight into
the official `mcif <https://github.com/hlt-mt/mcif>`_ package rather than
reimplementing any part of it. It is not registered anywhere in
``melteval.registry`` and never runs as part of ``inspect eval`` -- only via
``inspect score``, and only from wherever ``mcif-bench`` is installed.

Usage, from an environment with ``mcif-bench`` installed from the commit that
switched to ``mweralign`` (it pulls in ``jiwer``, ``whisper-normalizer``,
``bert-score``, ``unbabel-comet`` and ``mweralign``; PyPI still has the older
``mcif-bench`` 1.x, which drives the ``mwerSegmenter`` binary instead -- see
this module's last paragraph) and this package installed alongside it
(``pip install -e /path/to/melt-eval`` -- none of its own extras are needed,
just ``inspect_ai`` and ``huggingface_hub``, both base dependencies)::

    # generate first, wherever the checkpoint lives -- --no-score if that
    # environment cannot also carry mcif-bench's dependencies
    infra/runners/submit_eval.sh artemis /path/to/checkpoint configs/hf/mcif.yaml \\
        -T task_filter=chunked_asr -T dataset_id=mcif-short-fixed-en --no-score

    # then, from the mcif-bench environment
    inspect score path/to/log.eval \\
        --scorer melteval/mcif_scoring.py@mcif_official_asr_scorer

No ``-S`` arguments are needed: every sample already carries which
``(repo, revision, track, lang)`` produced it (see
``melteval.readers.mcif.MCIFReader``), so the reference file this scores
against is resolved straight from the log, the same revision generation used.

**Every member of every reference group must be in the log.** The official
functions reassemble a group's completions themselves, by id, and KeyError on
a missing one -- caught here and re-raised with the missing id named, but not
otherwise recoverable. A partial run (``-T limit=``, a debug slice) cannot be
scored this way; generate the whole ``dataset_id`` first.

**Translation re-segments with ``mweralign``, not an external binary.** The
official pipeline's ``MwerSegmenter`` used to shell out to RWTH's
``mwerSegmenter`` executable, which only ever existed as an x86 binary; since
``mcif-bench`` 2.0 it calls `mweralign
<https://pypi.org/project/mweralign/>`_ in-process, so there is nothing to
download, no ``MWERSEGMENTER_ROOT`` to set, and no reason the scorer cannot
run on aarch64. ``mweralign`` publishes x86_64 wheels only, so elsewhere
(aarch64) pip builds it from its sdist, which needs a C++17 compiler and has
no other requirement. Translation also downloads a COMET checkpoint on first
use. BERTScore downloads a baseline-rescaling file per language on first use.
Neither happens for ASR, which needs only ``jiwer``.

**MetricX is not the paper's metric.** ``mcif_trans_metricx_scorer`` scores
MCIF translation with MetricX-24 (hybrid XXL, reference-based; 0-25, lower is
better), on the same alignment the official COMET uses:

1. Each talk's hypotheses are joined and re-aligned with ``mweralign`` onto the
   official reference sentences, as ``score_st`` does.
2. Each (source, hypothesis, reference) triple goes through MetricX
   (``melteval/rescore.py``'s model); the result is the mean.

``mcif_trans_metricx_normalized_scorer`` does the same after lowercasing and
stripping punctuation from hypothesis and reference.
"""

from __future__ import annotations

import gzip

from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, Value, metric, scorer # type: ignore
from inspect_ai.solver import TaskState # type: ignore

from melteval.readers.mcif import download_reference_gz


def _mcif_source(scores: list[SampleScore]) -> tuple[str, str, str, str]:
    """Return the single ``(repo, revision, track, lang)`` every sample must
    agree on -- together, the only thing that decides which reference file
    this run is scored against.

    Raises:
        ValueError: If the samples disagree (score one ``dataset_id`` at a
            time), or lack this metadata entirely -- meaning they were not
            produced by :class:`melteval.readers.mcif.MCIFReader`, so there is
            no reference file for this module to go and fetch.
    """
    keys = {
        (
            str((s.sample_metadata or {}).get("repo", "")),
            str((s.sample_metadata or {}).get("revision", "")),
            str((s.sample_metadata or {}).get("track", "")),
            str((s.sample_metadata or {}).get("lang", "")),
        )
        for s in scores
    }
    if len(keys) > 1:
        raise ValueError(
            f"Mixed MCIF sources in one scoring run: {sorted(keys)}. Score one (track, "
            "language) combination at a time -- e.g. generate with a single -T dataset_id=."
        )
    key = next(iter(keys), ("", "", "", ""))
    if not all(key):
        raise ValueError(
            "Samples have no MCIF source metadata (repo/revision/track/lang). This scorer "
            "only works on a log produced from melteval.readers.mcif.MCIFReader -- e.g. "
            "melteval/tasks.py@chunked_asr against configs/hf/mcif.yaml."
        )
    return key


def _hypo_dict(scores: list[SampleScore]) -> dict[str, str]:
    """``{raw MCIF id: completion}``, as the official scoring functions index
    by the corpus's own id, not melteval's ``sample_key``."""
    return {
        str((s.sample_metadata or {}).get("cut_id", s.sample_id)): (s.score.metadata or {}).get(
            "hypothesis", ""
        )
        for s in scores
    }


def _read_official_reference(repo: str, revision: str, track: str, lang: str):
    """Download the exact reference file that generated *scores* and parse it
    with the official reader, so grouping/qa_type/source-transcript extraction
    all match the paper's own pipeline byte for byte."""
    from mcif.evaluation import read_reference # type: ignore

    ref_gz = download_reference_gz(repo, revision, track, lang)
    with gzip.open(ref_gz, "rb") as fh:
        return read_reference(fh, track, lang, modality="audio")


def _missing_completion_error(exc: KeyError, macro_task: str) -> ValueError:
    return ValueError(
        f"Missing completion for sample id {exc}, needed by a {macro_task} reference group. "
        "Official scoring needs every member of every group present in the log -- a partial "
        "run (`-T limit=`, a debug slice) cannot be scored this way; generate the whole "
        "dataset_id first."
    )


@metric
def official_asr_wer() -> Metric:
    """Corpus WER via ``mcif.evaluation.score_asr`` -- the paper's own metric:
    ``jiwer.wer`` after the exact normalizer (Whisper's English one) the
    official pipeline uses, not melteval's own."""

    def calculate(scores: list[SampleScore]) -> Value:
        if not scores:
            return 0.0
        repo, revision, track, lang = _mcif_source(scores)
        ref_dict = _read_official_reference(repo, revision, track, lang)
        if "ASR" not in ref_dict:
            raise ValueError(
                f"No ASR reference for track={track!r} lang={lang!r}. ASR is only defined "
                "for the English target -- score this log with official_trans_comet instead."
            )
        from mcif.evaluation import score_asr # type: ignore

        try:
            return score_asr(_hypo_dict(scores), ref_dict, lang)
        except KeyError as exc:
            raise _missing_completion_error(exc, "ASR") from exc

    return calculate


@metric
def official_trans_comet() -> Metric:
    """COMET via ``mcif.evaluation.score_st`` -- the paper's own metric, after
    the same ``mweralign`` resentence-alignment step the official evaluation
    performs. See this module's docstring for the COMET checkpoint download
    this pulls in on first use."""

    def calculate(scores: list[SampleScore]) -> Value:
        if not scores:
            return 0.0
        repo, revision, track, lang = _mcif_source(scores)
        ref_dict = _read_official_reference(repo, revision, track, lang)
        if "TRANS" not in ref_dict:
            raise ValueError(
                f"No TRANS reference for track={track!r} lang={lang!r}. TRANS is only "
                "defined for non-English targets -- score an English log with "
                "official_asr_wer instead."
            )
        from mcif.evaluation import score_st # type: ignore

        try:
            return score_st(_hypo_dict(scores), ref_dict, lang)
        except KeyError as exc:
            raise _missing_completion_error(exc, "TRANS") from exc

    return calculate


def _resegmented_trans(hypo_dict: dict[str, str], ref_dict, lang: str) -> list[dict[str, str]]:
    """The ``{src, mt, ref}`` triples ``mcif.evaluation.score_st`` hands COMET, built the same way.

    A short-track reference is a whole talk, one sentence per line, while the hypotheses are one per
    audio segment; ``mweralign`` re-segments a talk's joined hypotheses onto the reference sentences.
    ``score_st`` keeps these triples to itself, so this mirrors its loop (mcif-bench 2.0) to score them
    with another metric. Raises KeyError on a missing group member, as ``score_st`` does.
    """
    from mcif.evaluation import CHAR_LEVEL_LANGS, MwerSegmenter  # type: ignore

    segmenter = MwerSegmenter(character_level=(lang in CHAR_LEVEL_LANGS))
    triples = []
    for iid, ref_sample in ref_dict["TRANS"].items():
        ref_lines = ref_sample.reference.split("\n")
        src_lines = ref_sample.metadata["transcript"].split("\n")
        hypos = segmenter("\n".join(hypo_dict[i] for i in ref_sample.sample_ids), ref_lines)
        if not len(ref_lines) == len(src_lines) == len(hypos):
            raise ValueError(
                f"TRANS reference {iid}: {len(ref_lines)} target, {len(src_lines)} source and "
                f"{len(hypos)} re-segmented lines."
            )
        triples += [
            {"src": s.strip(), "mt": h.strip(), "ref": r.strip()} for h, r, s in zip(hypos, ref_lines, src_lines)
        ]
    return triples


@metric
def trans_metricx(normalized: bool = False) -> Metric:
    """MetricX-24 (hybrid XXL, reference-based; 0-25, lower is better) on the official re-segmentation.

    Not an MCIF metric -- the paper reports COMET -- but the same sentence-level (src, mt, ref) triples
    :func:`official_trans_comet` scores, so MCIF can be read on the scale the other ST sets use. The
    model and its input format are :mod:`melteval.rescore`'s.

    Args:
        normalized: Run hypothesis and reference through the normalizer ASR uses for their language
            (``english_for_en``: ``basic`` for de/it -- lowercase, no punctuation) after re-segmenting,
            so the alignment is the raw score's. The source is left as it is.
    """

    def calculate(scores: list[SampleScore]) -> Value:
        if not scores:
            return 0.0
        repo, revision, track, lang = _mcif_source(scores)
        ref_dict = _read_official_reference(repo, revision, track, lang)
        if "TRANS" not in ref_dict:
            raise ValueError(f"No TRANS reference for track={track!r} lang={lang!r}.")
        try:
            triples = _resegmented_trans(_hypo_dict(scores), ref_dict, lang)
        except KeyError as exc:
            raise _missing_completion_error(exc, "TRANS") from exc
        from melteval.rescore import metricx_input, metricx_predict
        from melteval.scorers import get_normalizer, normalizer_for_lang

        normalizer = get_normalizer(normalizer_for_lang("english_for_en", lang))

        def norm(text: str) -> str:
            # The normalizer turns punctuation into spaces: harmless for WER, which splits on them, but
            # MetricX reads the string itself.
            return " ".join(normalizer(text).split()) if normalized else text

        values = metricx_predict([metricx_input(t["src"], norm(t["mt"]), norm(t["ref"])) for t in triples])
        return sum(values) / len(values) if values else 0.0

    return calculate


@metric
def official_bertscore(macro_task: str) -> Metric:
    """BERTScore via ``mcif.evaluation``, for ``macro_task`` ``"QA"`` or
    ``"SUM"`` -- the paper's own metric for both."""

    def calculate(scores: list[SampleScore]) -> Value:
        if not scores:
            return 0.0
        repo, revision, track, lang = _mcif_source(scores)
        ref_dict = _read_official_reference(repo, revision, track, lang)
        if macro_task not in ref_dict:
            raise ValueError(
                f"No {macro_task} reference for track={track!r} lang={lang!r}. "
                f"Available: {sorted(ref_dict)}."
            )
        try:
            if macro_task == "QA":
                from mcif.evaluation import score_sqa # type: ignore

                score, _ = score_sqa(_hypo_dict(scores), ref_dict, lang, breakdown_qa_types=False)
            else:
                from mcif.evaluation import score_ssum # type: ignore

                score = score_ssum(_hypo_dict(scores), ref_dict, lang)
        except KeyError as exc:
            raise _missing_completion_error(exc, macro_task) from exc
        return score

    return calculate


async def _stash_hypothesis(state: TaskState, target: Target) -> Score:
    """Shared body for every scorer in this module: the actual metric is
    computed once, over the whole run, by re-downloading the official
    reference and calling straight into ``mcif.evaluation`` -- nothing
    meaningful is computed per sample here."""
    hypothesis = state.output.completion
    return Score(value={}, answer=hypothesis, metadata={"hypothesis": hypothesis})


@scorer(metrics=[official_asr_wer()])
def mcif_official_asr_scorer() -> Scorer:
    """Reproduces the MCIF paper's ASR metric. See this module's docstring."""
    return _stash_hypothesis


@scorer(metrics=[official_trans_comet()])
def mcif_official_trans_scorer() -> Scorer:
    """Reproduces the MCIF paper's translation metric. See this module's docstring."""
    return _stash_hypothesis


@scorer(metrics=[trans_metricx()])
def mcif_trans_metricx_scorer() -> Scorer:
    """MetricX-24 on MCIF translation, after the official re-segmentation. See :func:`trans_metricx`."""
    return _stash_hypothesis


@metric
def trans_metricx_normalized() -> Metric:
    """:func:`trans_metricx` on ASR-normalized hypothesis and reference."""
    return trans_metricx(normalized=True)


@scorer(metrics=[trans_metricx_normalized()])
def mcif_trans_metricx_normalized_scorer() -> Scorer:
    """MetricX-24 on MCIF translation, re-segmented, with ASR's normalization. See :func:`trans_metricx`."""
    return _stash_hypothesis


@scorer(metrics=[official_bertscore("QA")])
def mcif_official_qa_scorer() -> Scorer:
    """Reproduces the MCIF paper's QA metric. See this module's docstring."""
    return _stash_hypothesis


@scorer(metrics=[official_bertscore("SUM")])
def mcif_official_sum_scorer() -> Scorer:
    """Reproduces the MCIF paper's summarisation metric. See this module's docstring."""
    return _stash_hypothesis
