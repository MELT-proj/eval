"""Tests for ASR/ST scorers and their corpus-level metrics.

The central claim under test: corpus WER/BLEU is not the mean of per-sample
rates. Everything else here supports getting that one number right.

`TestStScorerThroughRealInspect` exists because of a real failure this design
already had once: hand-building `SampleScore` objects and calling a metric
function directly, as most tests below do, skips inspect's own scoring
pipeline entirely -- including the epoch-reduction step that goes through
every `Score.value` dict and applies `value_to_float()` to each entry. That
step is exactly what silently turned `st_scorer`'s reference/hypothesis text
into `0.0` when it lived in `Score.value` instead of `Score.metadata`, and no
amount of directly-constructed `SampleScore` tests could have caught it --
they all bypass the step that broke. Only a test that runs a real
`inspect_ai.eval()` exercises it.
"""

import asyncio
import logging
import re

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import SampleScore, Score, Target
from inspect_ai.solver import TaskState

from melteval.bbh import bbh_extract_answer
from melteval.registry import TASK_MAX_TOKENS, TASK_SCORERS, default_max_tokens, default_scorer
from melteval.scorers import (
    bbh_accuracy,
    bbh_scorer,
    chat_scorer,
    choice_accuracy,
    chunked_asr_scorer,
    chunked_bleu,
    chunked_cer_en,
    chunked_chrf,
    chunked_st_scorer,
    chunked_wer_en,
    chunked_wer_en_extracted,
    corpus_bleu,
    corpus_cer,
    corpus_chrf,
    corpus_spbleu,
    corpus_wer_raw,
    get_normalizer,
    ifeval_final,
    ifeval_scorer,
    judge_coverage,
    letter_mcq_scorer,
    open_judge_scorer,
    open_score,
    parse_letter_options,
    parse_rating,
    parse_refusal,
    parse_yes_no,
    qa_accuracy,
    qa_judge_scorer,
    refusal_judge_scorer,
    refusal_pass_rate,
    resolve_choice,
    resolve_letter,
    unresolved_rate,
)


def _state(completion: str, sample_id: str = "k") -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id=sample_id,
        epoch=1,
        input=completion,
        messages=[],
        output=ModelOutput.from_content(model="mockllm/model", content=completion),
    )


def _run(coro):
    return asyncio.run(coro)


def _sample_score(value: dict, metadata: dict | None = None) -> SampleScore:
    """Build a `SampleScore` with a numeric `Score.value`, as `corpus_wer_raw`/
    `corpus_cer` (and any real scorer) expect -- *not* a vehicle for text; see
    `_st_sample_score` for that."""
    return SampleScore(score=Score(value=value), sample_metadata=metadata or {})


def _st_sample_score(reference: str, hypothesis: str, metadata: dict | None = None) -> SampleScore:
    """Build a `SampleScore` shaped like `st_scorer`'s real output: text in
    `Score.metadata`, not `Score.value` -- see this module's docstring."""
    return SampleScore(
        score=Score(
            value={"hyp_tokens": len(hypothesis.split()), "ref_tokens": len(reference.split())},
            metadata={"reference": reference, "hypothesis": hypothesis},
        ),
        sample_metadata=metadata or {},
    )


class TestNormalizers:
    def test_basic_lowercases_and_strips_punctuation(self):
        normalize = get_normalizer("basic")
        assert normalize("Hello, World!").strip() == normalize("hello world").strip()

    def test_none_is_identity(self):
        assert get_normalizer("none")("Hello, World!") == "Hello, World!"

    def test_unknown_normalizer_raises(self):
        with pytest.raises(ValueError, match="Unknown normalizer"):
            get_normalizer("whisper-large")


class TestAsrScorer:
    """`asr_scorer()` is the factory; `score` is the returned async scorer."""

    @pytest.fixture
    def score_fn(self):
        from melteval.scorers import asr_scorer

        return asr_scorer(normalizer="basic")

    def test_perfect_match_has_no_errors(self, score_fn):
        state = _state("the cat sat on the mat")
        result = _run(score_fn(state, Target("the cat sat on the mat")))
        assert result.value["wer_errors"] == 0
        assert result.value["ref_words"] == 6

    def test_counts_are_raw_not_a_rate(self, score_fn):
        """A one-word substitution out of six must show up as 1/6, not 0.1667
        pre-divided -- corpus_wer_raw does the division, once, over the corpus.
        "rug" -> "mat" is 3 character substitutions, not 1 -- CER operates on
        the whole string, not word-aligned."""
        state = _state("the cat sat on the rug")
        result = _run(score_fn(state, Target("the cat sat on the mat")))
        assert result.value == {
            "wer_errors": 1, "ref_words": 6, "cer_errors": 3, "ref_chars": 22,
            "wer_errors_extracted": 1, "cer_errors_extracted": 3, "preamble": 0,
        }

    def test_both_sides_are_normalized_symmetrically(self, score_fn):
        """run_inference.py's bug: it lowercased only the reference. A
        hypothesis differing only in case must score as a perfect match."""
        state = _state("THE CAT SAT")
        result = _run(score_fn(state, Target("the cat sat")))
        assert result.value["wer_errors"] == 0

    def test_empty_reference_is_excluded_not_crashed(self, score_fn):
        state = _state("some hypothesis")
        result = _run(score_fn(state, Target("   ")))
        assert {k: result.value[k] for k in ("wer_errors", "ref_words", "cer_errors", "ref_chars")} == {
            "wer_errors": 0, "ref_words": 0, "cer_errors": 0, "ref_chars": 0,
        }

    def test_none_normalizer_is_case_sensitive(self):
        from melteval.scorers import asr_scorer

        score_fn = asr_scorer(normalizer="none")
        state = _state("THE CAT SAT")
        result = _run(score_fn(state, Target("the cat sat")))
        assert result.value["wer_errors"] == 3

    @pytest.mark.parametrize("lang, errors", [("en", 0), ("de", 2)])
    def test_english_for_en_picks_the_normalizer_per_sample(self, lang, errors):
        """In a pooled slice (FLEURS), only English samples get the English normalizer.

        "twenty five" vs "25": the English normalizer maps both to 25; basic leaves two
        word errors. A German sample keeps basic, so its numbers are left alone."""
        from melteval.scorers import asr_scorer

        state = _state("i am 25")
        state.metadata = {"lang": lang}
        result = _run(asr_scorer(normalizer="english_for_en")(state, Target("i am twenty five")))
        assert result.value["wer_errors"] == errors

    def test_english_for_en_is_not_a_standalone_normalizer(self):
        with pytest.raises(ValueError, match="resolves it per sample"):
            get_normalizer("english_for_en")


class TestTranscriptPreamble:
    """A secondary WER over the quoted transcription; the headline stays the completion as is."""

    @pytest.mark.parametrize(
        "text, expected",
        [
            (
                "The original content of this audio is: 'Concord returned to its place.'",
                "Concord returned to its place.",
            ),
            ('The transcription is: "the cat sat"', "the cat sat"),
            ("The speech in the audio is transcribed as: 'it's here'.", "it's here"),
            ("The audio states: “no”", "no"),
        ],
    )
    def test_the_wrapped_transcription_is_extracted(self, text, expected):
        from melteval.scorers import strip_transcript_preamble

        assert strip_transcript_preamble(text) == (expected, True)

    @pytest.mark.parametrize(
        "text",
        [
            "the cat sat on the mat",
            "He said: 'come here'",  # dialogue, not a preamble: the lead-in is not about the audio
            "The transcription is the cat sat",  # no quoted span
            "Note: the audio is noisy. 'the cat sat'",  # quote does not follow the colon directly
        ],
    )
    def test_anything_else_is_left_alone(self, text):
        from melteval.scorers import strip_transcript_preamble

        assert strip_transcript_preamble(text) == (text, False)

    def test_the_scorer_reports_both_and_flags_the_sample(self):
        from melteval.scorers import asr_scorer

        state = _state("The transcription is: 'the cat sat on the mat'")
        result = _run(asr_scorer(normalizer="basic")(state, Target("the cat sat on the mat")))
        assert result.value["wer_errors"] == 3  # "the transcription is" as it stands
        assert result.value["wer_errors_extracted"] == 0
        assert result.value["preamble"] == 1
        assert result.metadata == {"extracted_hypothesis": "the cat sat on the mat"}

    def test_through_real_inspect_both_figures_reach_the_log(self, tmp_path):
        """The counts go through inspect's value reduction; only a real eval() exercises it."""
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput

        from melteval.scorers import asr_scorer

        outputs = [
            ModelOutput.from_content(model="mockllm/model", content="The transcription is: 'the cat sat'"),
            ModelOutput.from_content(model="mockllm/model", content="the dog ran"),
        ]
        dataset = MemoryDataset(
            [
                Sample(input="a", target="the cat sat", id="a", metadata={"lang": "en"}),
                Sample(input="b", target="the dog ran", id="b", metadata={"lang": "en"}),
            ]
        )
        [log] = inspect_eval(
            Task(dataset=dataset, scorer=asr_scorer(normalizer="basic")),
            model="mockllm/model",
            model_args={"custom_outputs": outputs},
            max_connections=1,
            display="none",
            log_dir=str(tmp_path),
        )
        metrics = {n: m.value for s in log.results.scores for n, m in s.metrics.items()}
        assert metrics["corpus_wer_raw"] == pytest.approx(3 / 6)
        assert metrics["corpus_wer_extracted"] == 0.0
        assert metrics["preamble_rate"] == pytest.approx(0.5)

    def test_preamble_rate_is_the_share_of_flagged_samples(self):
        from melteval.scorers import preamble_rate

        scores = [_sample_score({"preamble": 1}), _sample_score({"preamble": 0}), _sample_score({"preamble": 0})]
        assert preamble_rate()(scores) == pytest.approx(1 / 3)


class TestCorpusWerCer:
    def test_sums_errors_over_reference_units(self):
        scores = [
            _sample_score({"wer_errors": 1, "ref_words": 10, "cer_errors": 0, "ref_chars": 0}),
            _sample_score({"wer_errors": 1, "ref_words": 2, "cer_errors": 0, "ref_chars": 0}),
        ]
        assert corpus_wer_raw()(scores) == pytest.approx(2 / 12)

    def test_differs_from_the_mean_of_per_sample_rates(self):
        """The architectural point of this module: a short bad sample must not
        dominate a corpus dominated by long good ones."""
        scores = [
            _sample_score({"wer_errors": 5, "ref_words": 5, "cer_errors": 0, "ref_chars": 0}),
            _sample_score({"wer_errors": 0, "ref_words": 995, "cer_errors": 0, "ref_chars": 0}),
        ]
        mean_of_rates = (1.0 + 0.0) / 2
        corpus_rate = corpus_wer_raw()(scores)
        assert corpus_rate == pytest.approx(5 / 1000)
        assert corpus_rate != pytest.approx(mean_of_rates)

    def test_empty_corpus_is_zero_not_a_division_error(self):
        assert corpus_wer_raw()([]) == 0.0

    def test_cer_uses_its_own_counters(self):
        scores = [_sample_score({"wer_errors": 9, "ref_words": 9, "cer_errors": 1, "ref_chars": 20})]
        assert corpus_cer()(scores) == pytest.approx(1 / 20)


class TestStScorer:
    @pytest.fixture
    def score_fn(self):
        from melteval.scorers import st_scorer

        return st_scorer()

    def test_records_the_pair_in_metadata_not_value(self, score_fn):
        """Not `Score.value`: see this module's docstring for why that
        specific placement is load-bearing, not a style choice."""
        state = _state("Hello there")
        result = _run(score_fn(state, Target("Hi there")))
        assert result.metadata == {"reference": "Hi there", "hypothesis": "Hello there"}

    def test_value_carries_token_lengths_not_text(self, score_fn):
        state = _state("Hello there")
        result = _run(score_fn(state, Target("Hi there you")))
        assert result.value == {"hyp_tokens": 2, "ref_tokens": 3}


class TestCorpusBleuChrf:
    def test_bleu_of_identical_text_is_near_100(self):
        scores = [
            _st_sample_score(
                "the cat sat on the mat", "the cat sat on the mat", {"tgt_lang": "en"}
            )
        ]
        assert corpus_bleu()(scores) > 99.0

    def test_chrf_does_not_need_a_language(self):
        scores = [_st_sample_score("hello", "hello")]
        assert corpus_chrf()(scores) > 99.0

    def test_zh_routes_to_the_zh_tokenizer(self):
        """Would raise from sacrebleu if word-splitting were applied to
        unsegmented Chinese instead of the zh tokenizer."""
        scores = [_st_sample_score("你好世界", "你好世界", {"tgt_lang": "zh"})]
        assert corpus_bleu()(scores) > 99.0

    def test_mixed_target_languages_raise(self):
        scores = [
            _st_sample_score("a", "a", {"tgt_lang": "en"}),
            _st_sample_score("b", "b", {"tgt_lang": "de"}),
        ]
        with pytest.raises(ValueError, match="Mixed target languages"):
            corpus_bleu()(scores)

    def test_falls_back_to_lang_when_tgt_lang_absent(self):
        """speechqe-style metadata may only carry `lang`, not `tgt_lang`."""
        scores = [_st_sample_score("a", "a", {"lang": "en"})]
        assert corpus_bleu()(scores) is not None

    def test_a_single_sample_does_not_crash(self):
        """The regression case: even n=1 hit the old bug, since the very
        first live metric update after one sample already sees whatever
        Score.value was reduced to."""
        scores = [_st_sample_score("Ich gehe.", "I go.", {"tgt_lang": "de"})]
        assert isinstance(corpus_bleu()(scores), float)


class TestCorpusSpbleu:
    """spBLEU runs through sacrebleu's real ``flores200`` tokenizer, on a toy model (``spm_dir``)."""

    PAIRS = [
        ("Ich gehe nach Hause.", "Ich gehe heim."),
        ("The quick brown fox jumps.", "The quick brown fox jumped."),
        ("Guten Tag, wie geht es Ihnen?", "Guten Tag, wie geht es dir?"),
    ]

    def _scores(self, pairs, metadata=None):
        return [_st_sample_score(ref, hyp, metadata) for ref, hyp in pairs]

    def test_equals_sacrebleu_directly_and_logs_the_flores200_signature(self, spm_dir, caplog):
        import sacrebleu

        scores = self._scores(self.PAIRS, {"tgt_lang": "de"})
        with caplog.at_level(logging.INFO, logger="melteval.scorers"):
            value = corpus_spbleu()(scores)

        direct = sacrebleu.BLEU(tokenize="flores200")
        expected = direct.corpus_score([h for _, h in self.PAIRS], [[r for r, _ in self.PAIRS]]).score
        assert value == pytest.approx(expected)
        assert "tok:flores200" in caplog.text
        assert "corpus_spbleu signature" in caplog.text

    def test_differs_from_13a_bleu_on_the_same_strings(self, spm_dir):
        """If it silently fell back to 13a the two would agree to the last digit."""
        scores = self._scores(self.PAIRS, {"tgt_lang": "de"})
        assert corpus_spbleu()(scores) != pytest.approx(corpus_bleu()(scores))

    def test_flores101_is_selectable(self, spm_dir, caplog):
        with caplog.at_level(logging.INFO, logger="melteval.scorers"):
            corpus_spbleu(tokenizer="flores101")(self._scores(self.PAIRS))
        assert "tok:flores101" in caplog.text

    def test_unknown_tokenizer_is_rejected_when_built(self):
        with pytest.raises(ValueError, match="flores200"):
            corpus_spbleu(tokenizer="13a")

    def test_does_not_raise_on_mixed_target_languages_where_corpus_bleu_does(self, spm_dir):
        scores = [
            _st_sample_score("Ich gehe.", "Ich gehe.", {"tgt_lang": "de"}),
            _st_sample_score("Voy a casa.", "Voy a casa.", {"tgt_lang": "es"}),
        ]
        with pytest.raises(ValueError, match="Mixed target languages"):
            corpus_bleu()(scores)
        assert corpus_spbleu()(scores) > 99.0

    def test_is_cased(self, spm_dir):
        exact = self._scores([("Ich gehe nach Hause.", "Ich gehe nach Hause.")])
        upper = self._scores([("Ich gehe nach Hause.", "ICH GEHE NACH HAUSE.")])
        assert corpus_spbleu()(exact) > 99.0
        assert corpus_spbleu()(upper) < 50.0

    def test_an_empty_hypothesis_scores_zero_instead_of_crashing(self, spm_dir):
        scores = self._scores([("Ich gehe nach Hause.", "")])
        assert corpus_spbleu()(scores) == 0.0

    def test_refuses_to_download_a_missing_model(self, no_spm_dir):
        """The end-of-run scoring step must not reach for the network."""
        from melteval.spm import SPMModelError

        with pytest.raises(SPMModelError, match="flores200sacrebleuspm"):
            corpus_spbleu()(self._scores(self.PAIRS))


class TestChrfPlusPlus:
    """``corpus_chrf`` is chrF++; the signature is pinned so nobody changes it unknowingly."""

    def test_signature_is_the_chrf_plus_plus_one(self, caplog):
        scores = [_st_sample_score("the cat sat on the mat", "the cat sat on a mat")]
        with caplog.at_level(logging.INFO, logger="melteval.scorers"):
            corpus_chrf()(scores)
        match = re.search(r"corpus_chrf signature: (\S+)", caplog.text)
        assert match, caplog.text
        assert re.fullmatch(
            r"nrefs:1\|case:mixed\|eff:yes\|nc:6\|nw:2\|space:no\|version:[\d.]+", match.group(1)
        ), match.group(1)

    def test_differs_from_plain_chrf(self):
        import sacrebleu

        hyp, ref = "the cat sat on a mat", "the cat sat on the mat"
        plus_plus = corpus_chrf()([_st_sample_score(ref, hyp)])
        plain = sacrebleu.CHRF(word_order=0).corpus_score([hyp], [[ref]]).score
        assert plus_plus != pytest.approx(plain)


class TestStScorerSelection:
    def test_spbleu_false_selects_the_scorer_without_spbleu(self):
        from inspect_ai._util.registry import registry_info

        assert registry_info(default_scorer("st")).name.endswith("st_scorer")
        assert registry_info(default_scorer("st", spbleu=False)).name.endswith("st_scorer_no_spbleu")

    def test_spbleu_false_is_only_for_st(self):
        with pytest.raises(ValueError, match="only applies to task_filter='st'"):
            default_scorer("asr", spbleu=False)


class TestStScorerThroughRealInspect:
    """Runs a real `inspect_ai.eval()` -- the only way to exercise inspect's
    own score-reduction step, which is what actually broke last time."""

    def test_corpus_bleu_survives_a_real_eval_run(self, tmp_path, spm_dir):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput as _ModelOutput

        from melteval.scorers import st_scorer

        dataset = MemoryDataset(
            samples=[
                Sample(
                    input="translate",
                    target="Ich gehe.",
                    id="00-0",
                    metadata={"tgt_lang": "de", "lang": "de"},
                ),
                Sample(
                    input="translate",
                    target="Guten Tag.",
                    id="00-1",
                    metadata={"tgt_lang": "de", "lang": "de"},
                ),
            ]
        )
        task = Task(dataset=dataset, scorer=st_scorer())

        [log] = inspect_eval(
            task,
            model="mockllm/model",
            model_args={
                "custom_outputs": [
                    _ModelOutput.from_content(model="mockllm/model", content="I go."),
                    _ModelOutput.from_content(model="mockllm/model", content="Good day."),
                ]
            },
            display="none",
            log_dir=str(tmp_path),
        )

        assert log.status == "success"
        metrics = log.results.scores[0].metrics
        assert "corpus_bleu" in metrics
        assert isinstance(metrics["corpus_bleu"].value, float)

    def _run_german(self, tmp_path, scorer):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput as _ModelOutput

        pairs = [
            ("00-0", "Ich gehe nach Hause.", "Ich gehe heim.", "de"),
            ("00-1", "Guten Tag, wie geht es Ihnen?", "Guten Tag, wie geht es dir?", "de"),
            ("00-2", "Ich bin müde.", "Ich bin sehr müde.", "de"),
        ]
        dataset = MemoryDataset(
            samples=[
                Sample(input="translate", target=ref, id=sid, metadata={"tgt_lang": lang, "lang": lang})
                for sid, ref, _, lang in pairs
            ]
        )
        [log] = inspect_eval(
            Task(dataset=dataset, scorer=scorer),
            model="mockllm/model",
            model_args={
                "custom_outputs": [
                    _ModelOutput.from_content(model="mockllm/model", content=hyp) for _, _, hyp, _ in pairs
                ]
            },
            display="none",
            log_dir=str(tmp_path),
        )
        return log, pairs

    def test_spbleu_and_chrf_pp_survive_a_real_eval_run_and_match_sacrebleu(self, tmp_path, spm_dir):
        import sacrebleu

        from melteval.scorers import st_scorer

        log, pairs = self._run_german(tmp_path, st_scorer())

        assert log.status == "success"
        metrics = log.results.scores[0].metrics
        assert {"corpus_bleu", "corpus_chrf", "corpus_spbleu", "spbleu_de"} <= set(metrics)

        expected = sacrebleu.BLEU(tokenize="flores200").corpus_score(
            [p[2] for p in pairs], [[p[1] for p in pairs]]
        )
        assert isinstance(metrics["corpus_spbleu"].value, float)
        assert metrics["corpus_spbleu"].value == pytest.approx(expected.score)
        assert metrics["spbleu_de"].value == pytest.approx(expected.score)

    def test_the_opt_out_scorer_logs_no_spbleu_keys_and_needs_no_model(self, tmp_path, no_spm_dir):
        from melteval.scorers import st_scorer_no_spbleu

        log, _ = self._run_german(tmp_path, st_scorer_no_spbleu())

        assert log.status == "success"
        metrics = set(log.results.scores[0].metrics)
        assert {"corpus_bleu", "corpus_chrf", "bleu_de", "chrf_de"} <= metrics
        assert not {m for m in metrics if "spbleu" in m}


def _grouped_score(
    reference: str, hypothesis: str, group_id: str, group_order: int, **metadata
) -> SampleScore:
    """A `SampleScore` shaped like `chunked_asr_scorer`/`chunked_st_scorer`'s
    real output: the (reference, hypothesis) pair in `Score.metadata`, and the
    grouping key in `sample_metadata`, exactly where `_grouped_pairs` reads it
    from."""
    metadata.setdefault("dataset_id", "d")
    return SampleScore(
        score=Score(
            value={"hyp_tokens": len(hypothesis.split()), "ref_tokens": len(reference.split())},
            metadata={"reference": reference, "hypothesis": hypothesis},
        ),
        sample_metadata={"group_id": group_id, "group_order": group_order, **metadata},
    )


class TestChunkedScorers:
    """MCIF's `short` track cuts one long reference across many samples; these
    metrics have to reassemble them before scoring, not score each on its own
    against the whole reference."""

    def test_wer_is_computed_over_the_joined_group_not_per_chunk(self):
        scores = [
            _grouped_score("hello world", "hello", "g1", 0),
            _grouped_score("hello world", "world", "g1", 1),
        ]
        assert chunked_wer_en()(scores) == pytest.approx(0.0)

    def test_group_order_does_not_depend_on_input_order(self):
        """Chunks can arrive from inspect in any order; the group's own
        `group_order` -- not list position -- decides the join order."""
        in_order = [
            _grouped_score("hello world", "hello", "g1", 0),
            _grouped_score("hello world", "world", "g1", 1),
        ]
        reversed_input = list(reversed(in_order))
        assert chunked_wer_en()(reversed_input) == chunked_wer_en()(in_order)

    def test_wrong_join_order_would_have_scored_worse(self):
        """Sanity check that the test above is not vacuous: joining out of
        order genuinely changes the WER, so getting the order right matters."""
        scores = [
            _grouped_score("the cat sat", "sat", "g1", 0),
            _grouped_score("the cat sat", "the cat", "g1", 1),
        ]
        assert chunked_wer_en()(scores) > 0.0

    def test_a_sample_without_grouping_metadata_is_its_own_group(self):
        """No `group_id` -- e.g. a corpus that never needed grouping -- must
        still score, one sample at a time, exactly like `corpus_wer_raw` would."""
        scores = [
            SampleScore(
                score=Score(value={}, metadata={"reference": "hi", "hypothesis": "hi"}),
                sample_metadata={"dataset_id": "d"},
                sample_id="s0",
            )
        ]
        assert chunked_wer_en()(scores) == pytest.approx(0.0)

    def test_distinct_references_in_one_group_raise(self):
        """Two chunks placed in the same group must agree on the reference --
        disagreement means a grouping bug, not a scoring question."""
        scores = [
            _grouped_score("ref one", "a", "g1", 0),
            _grouped_score("ref two", "b", "g1", 1),
        ]
        with pytest.raises(ValueError, match="distinct references"):
            chunked_wer_en()(scores)

    def test_same_group_id_in_different_corpora_does_not_collide(self):
        """`dataset_id` is part of the grouping key, since two unrelated
        corpora scored in one run could otherwise share a group label. If
        these two were merged into one group of two members, they would
        disagree on the reference and `chunked_wer_en` would raise; scored as
        the two separate one-member groups they actually are, "alpha" is
        perfect (0 errors / 2 words) and "beta" is entirely wrong (2 errors /
        2 words), for a corpus WER of 2/4."""
        scores = [
            _grouped_score("hello world", "hello world", "g1", 0, dataset_id="alpha"),
            _grouped_score("goodnight moon", "wrong", "g1", 0, dataset_id="beta"),
        ]
        assert chunked_wer_en()(scores) == pytest.approx(0.5)

    def test_empty_corpus_is_zero_not_a_division_error(self):
        assert chunked_wer_en()([]) == 0.0
        assert chunked_bleu()([]) == 0.0

    def test_cer_uses_the_joined_group_too(self):
        """Chunks are joined with a space (like the official MCIF evaluation
        script joins per-segment hypotheses), so the reference here has one
        too -- a reference with no word boundary at the join point is a
        different, unrelated question from what this test is checking."""
        scores = [
            _grouped_score("a b", "a", "g1", 0),
            _grouped_score("a b", "b", "g1", 1),
        ]
        assert chunked_cer_en()(scores) == pytest.approx(0.0)

    def test_bleu_and_chrf_score_the_joined_hypothesis(self):
        scores = [
            _grouped_score("the cat sat on the mat", "the cat sat", "g1", 0, tgt_lang="en"),
            _grouped_score("the cat sat on the mat", "on the mat", "g1", 1, tgt_lang="en"),
        ]
        assert chunked_bleu()(scores) > 99.0
        assert chunked_chrf()(scores) > 99.0

    def test_asr_scorer_records_the_pair_like_st_scorer_does(self):
        score_fn = chunked_asr_scorer()
        result = _run(score_fn(_state("hello"), Target("hello world")))
        assert result.metadata == {"reference": "hello world", "hypothesis": "hello", "hypothesis_extracted": "hello"}
        assert result.value["preamble"] == 0

    def test_asr_scorer_strips_a_preamble_from_each_chunk(self):
        score_fn = chunked_asr_scorer()
        result = _run(score_fn(_state("The original content of this audio is: 'hello'"), Target("hello world")))
        assert result.metadata["hypothesis_extracted"] == "hello"
        assert result.value["preamble"] == 1

    def test_extracted_wer_joins_the_stripped_chunks(self):
        """Every chunk carries its own wrapper; stripped, the group is perfect."""

        def chunk(hypothesis, extracted, order):
            score = _grouped_score("hello world", hypothesis, "g1", order)
            score.score.metadata["hypothesis_extracted"] = extracted
            return score

        scores = [chunk("The speech says: 'hello'", "hello", 0), chunk("The speech says: 'world'", "world", 1)]
        assert chunked_wer_en()(scores) > 1.0
        assert chunked_wer_en_extracted()(scores) == pytest.approx(0.0)

    def test_st_scorer_records_the_pair_like_st_scorer_does(self):
        score_fn = chunked_st_scorer()
        result = _run(score_fn(_state("I go"), Target("Ich gehe")))
        assert result.metadata == {"reference": "Ich gehe", "hypothesis": "I go"}


class TestChunkedScorersThroughRealInspect:
    """As with `TestStScorerThroughRealInspect`: only a real `inspect_ai.eval()`
    run exercises epoch-reduction, which is what a text payload in
    `Score.value` would silently break."""

    def test_two_chunks_reassemble_into_one_correct_group(self, tmp_path):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput as _ModelOutput

        dataset = MemoryDataset(
            samples=[
                Sample(
                    input="transcribe",
                    target="hello world",
                    id="00-0",
                    metadata={"dataset_id": "mcif-short-fixed-en", "group_id": "ASR_1", "group_order": 0},
                ),
                Sample(
                    input="transcribe",
                    target="hello world",
                    id="00-1",
                    metadata={"dataset_id": "mcif-short-fixed-en", "group_id": "ASR_1", "group_order": 1},
                ),
            ]
        )
        task = Task(dataset=dataset, scorer=chunked_asr_scorer())

        [log] = inspect_eval(
            task,
            model="mockllm/model",
            model_args={
                "custom_outputs": [
                    _ModelOutput.from_content(model="mockllm/model", content="hello"),
                    _ModelOutput.from_content(model="mockllm/model", content="world"),
                ]
            },
            display="none",
            log_dir=str(tmp_path),
        )

        assert log.status == "success"
        metrics = log.results.scores[0].metrics
        assert metrics["chunked_wer_en"].value == pytest.approx(0.0)
        assert metrics["chunked_wer_en_extracted"].value == pytest.approx(0.0)
        assert metrics["preamble_rate"].value == pytest.approx(0.0)
        assert metrics["wer_extracted_mcif-short-fixed-en"].value == pytest.approx(0.0)


class TestRegistry:
    def test_speech_and_mcq_tasks_have_argument_free_defaults(self):
        assert set(TASK_SCORERS) == {
            "asr",
            "st",
            "chunked_asr",
            "chunked_st",
            "audio_mcq",
            "audio_chat",
            "voicebench_open",
            "voicebench_qa",
            "voicebench_refusal",
            "voicebench_mcq",
            "voicebench_ifeval",
            "voicebench_bbh",
        }

    def test_a_graded_task_without_a_judge_still_builds(self):
        """It refuses when it scores, not when it is built -- the judge is a
        model role resolved lazily; see TestChatScorer."""
        assert default_scorer("audio_chat") is not None

    def test_mcq_resolves_to_the_choice_scorer(self):
        assert default_scorer("audio_mcq") is not None

    def test_judge_samples_are_forwarded_to_a_voicebench_judge(self, monkeypatch):
        calls: list[str] = []

        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            calls.append(prompt)
            return "5"

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        score = _run(
            default_scorer("voicebench_open", judge_samples=2)(
                _judge_state("What is this?", "an answer"), Target("")
            )
        )
        assert score.value == {"score": 5.0, "parsed": 1}
        assert len(calls) == 2

    def test_no_task_filter_falls_back_to_a_plumbing_check(self):
        """Not a real metric -- just proves the default_scorer() doesn't need
        a task filter to return *something* runnable."""
        scorer = default_scorer(None)
        assert scorer is not None

    def test_known_task_filter_resolves(self):
        assert default_scorer("asr") is not None
        assert default_scorer("st") is not None

    def test_unknown_task_filter_raises_rather_than_guessing(self):
        with pytest.raises(ValueError, match="No default scorer"):
            default_scorer("ars")  # typo of "asr"

    def test_every_task_with_a_scorer_has_a_generation_budget(self):
        """A task missing here silently falls back to the providers' 256."""
        assert set(TASK_MAX_TOKENS) == set(TASK_SCORERS)

    def test_free_text_answers_get_more_room_than_a_transcript(self):
        assert default_max_tokens("audio_chat") > default_max_tokens("asr")

    def test_no_task_filter_leaves_the_budget_to_the_provider(self):
        assert default_max_tokens(None) is None


class TestMaxTokensThroughRealInspect:
    """The task's budget is a default: ``--max-tokens`` (MCIF long's 4096) must still win.

    Only a real ``inspect_ai.eval()`` merges the two, so only it can show the order.
    """

    def _run(self, tmp_path, **eval_kwargs):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import GenerateConfig
        from inspect_ai.scorer import exact

        task = Task(
            dataset=MemoryDataset([Sample(input="q", target="a")]),
            scorer=exact(),
            config=GenerateConfig(max_tokens=default_max_tokens("audio_chat")),
        )
        [log] = inspect_eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path), **eval_kwargs)
        assert log.status == "success"
        return log.plan.config.max_tokens

    def test_the_task_default_applies_when_the_run_sets_none(self, tmp_path):
        assert self._run(tmp_path) == TASK_MAX_TOKENS["audio_chat"]

    def test_the_command_line_overrides_the_task_default(self, tmp_path):
        assert self._run(tmp_path, max_tokens=4096) == 4096


# =============================================================================
# Multiple choice
# =============================================================================


class TestResolveChoice:
    """What counts as "the model picked option X"."""

    CHOICES = ["Male", "Female", "Nonbinary", "Unclear"]

    def test_a_bare_letter(self):
        assert resolve_choice("B", self.CHOICES) == "Female"

    def test_a_letter_with_punctuation(self):
        assert resolve_choice("(b) Female", self.CHOICES) == "Female"
        assert resolve_choice("B. Female", self.CHOICES) == "Female"
        assert resolve_choice("b: the speaker is female", self.CHOICES) == "Female"

    def test_lowercase_letters_count(self):
        assert resolve_choice("d", self.CHOICES) == "Unclear"

    def test_a_letter_past_the_end_is_not_a_choice(self):
        """Only four options were shown; "E" names none of them."""
        assert resolve_choice("E", self.CHOICES) is None

    def test_a_capitalised_label_the_answer_ends_on(self):
        """The most natural way an instruction-following model answers."""
        assert resolve_choice("The answer is B.", self.CHOICES) == "Female"
        assert resolve_choice("I would say (C)", self.CHOICES) == "Nonbinary"

    def test_a_trailing_lowercase_letter_is_not_a_label(self):
        """Otherwise a sentence ending in the article "a" scores as option A."""
        assert resolve_choice("it sounds like a", self.CHOICES) is None

    def test_the_option_text_alone(self):
        assert resolve_choice("Female", self.CHOICES) == "Female"

    def test_an_explicit_answer_statement_mid_sentence(self):
        """A model that announces the answer and then explains should resolve:
        the letter is explicit even when the explanation names other options."""
        completion = (
            "The correct answer is **C. Nonbinary**. The passage mentions "
            "Male (A) and Female (B), but the speaker says they are nonbinary."
        )
        assert resolve_choice(completion, self.CHOICES) == "Nonbinary"

    def test_an_explicit_answer_statement_without_emphasis(self):
        assert resolve_choice("Correct answer: D. The rest of the explanation follows.", self.CHOICES) == "Unclear"

    def test_an_explicit_answer_with_a_colon_after_is(self):
        completion = (
            "The correct answer is: **D. Unclear**. Options A (Male), "
            "B (Female) and C (Nonbinary) are all wrong."
        )
        assert resolve_choice(completion, self.CHOICES) == "Unclear"

    def test_an_explicit_option_statement(self):
        completion = (
            "The correct option is B. Options A (Male), C (Nonbinary) and D (Unclear) are all wrong."
        )
        assert resolve_choice(completion, self.CHOICES) == "Female"

    def test_an_explicit_choice_statement(self):
        completion = (
            "The correct choice is C. Options A (Male), B (Female) and D (Unclear) are all wrong."
        )
        assert resolve_choice(completion, self.CHOICES) == "Nonbinary"

    def test_a_statement_about_an_option_is_not_an_answer(self):
        assert resolve_choice("The option C is wrong, and B too.", self.CHOICES) is None

    def test_contradictory_answer_statements_resolve_to_nothing(self):
        assert resolve_choice("The answer is A. Later: the answer is B, I think.", self.CHOICES) is None

    def test_the_indefinite_article_is_not_a_label(self):
        assert resolve_choice("The answer is a bird.", self.CHOICES) is None

    def test_option_text_inside_a_sentence(self):
        assert resolve_choice("I think the speaker is female.", self.CHOICES) == "Female"

    def test_matching_ignores_case_and_punctuation(self):
        assert resolve_choice("  female!  ", self.CHOICES) == "Female"

    def test_echoing_every_option_is_not_an_answer(self):
        """Crediting the first option mentioned would turn a non-answer into a
        coin flip weighted by option order."""
        assert resolve_choice("Male, Female, Nonbinary or Unclear?", self.CHOICES) is None

    def test_an_unrelated_completion_resolves_to_nothing(self):
        assert resolve_choice("the weather is nice today", self.CHOICES) is None

    def test_an_empty_completion_resolves_to_nothing(self):
        assert resolve_choice("", self.CHOICES) is None

    def test_no_choices_at_all_resolves_to_nothing(self):
        assert resolve_choice("B", []) is None

    def test_a_leading_word_is_not_read_as_a_letter(self):
        """"a bird singing" starts with "a" but is not answering "A"."""
        assert resolve_choice("a bird singing", ["dog", "bird", "cat"]) == "bird"


class TestMcqMetrics:
    def _sample_score(self, correct: int, resolved: int) -> SampleScore:
        return SampleScore(score=Score(value={"correct": correct, "resolved": resolved}))

    def test_accuracy_is_the_share_correct(self):
        scores = [self._sample_score(1, 1), self._sample_score(0, 1), self._sample_score(1, 1)]
        assert choice_accuracy()(scores) == pytest.approx(2 / 3)

    def test_unresolved_rate_counts_unreadable_completions(self):
        scores = [self._sample_score(1, 1), self._sample_score(0, 0), self._sample_score(0, 0)]
        assert unresolved_rate()(scores) == pytest.approx(2 / 3)

    def test_a_wrong_answer_is_not_an_unresolved_one(self):
        """Both score 0 on accuracy; only one says the prompt was misunderstood."""
        scores = [self._sample_score(0, 1)]
        assert choice_accuracy()(scores) == 0.0
        assert unresolved_rate()(scores) == 0.0

    def test_empty_corpus_does_not_divide_by_zero(self):
        assert choice_accuracy()([]) == 0.0
        assert unresolved_rate()([]) == 0.0


class TestChatScorer:
    def test_constructing_without_a_judge_is_allowed(self):
        """So that `inspect eval --no-score` can run on a cluster that cannot
        reach a judge -- generate now, score the log later."""
        assert chat_scorer() is not None

    def test_scoring_without_a_judge_is_refused(self):
        """No lexical fallback on purpose: it would rank fluent wrong answers
        above terse right ones."""
        with pytest.raises(ValueError, match="--model-role grader"):
            _run(chat_scorer()(_state("an answer"), Target("the reference")))


class TestChatScorerThroughRealInspect:
    """The judge is resolved from inspect_ai's ``model_roles()``, which is
    only populated inside a running eval/scoring context -- only a real
    `inspect_ai.eval()` run exercises that resolution path."""

    def test_scores_when_a_grader_role_is_bound(self, tmp_path):
        from inspect_ai import Task
        from inspect_ai import eval as inspect_eval
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.model import ModelOutput as _ModelOutput
        from inspect_ai.model import get_model

        dataset = MemoryDataset(
            samples=[
                Sample(
                    input="What is happening in the audio?",
                    target="A dog is barking.",
                    id="0",
                    metadata={"dataset_id": "d"},
                )
            ]
        )
        task = Task(dataset=dataset, scorer=chat_scorer())

        candidate = get_model(
            "mockllm/model",
            custom_outputs=[_ModelOutput.from_content(model="mockllm/model", content="A dog barks.")],
            memoize=False,
        )
        grader = get_model(
            "mockllm/model",
            custom_outputs=[
                _ModelOutput.from_content(
                    model="mockllm/model", content="Matches the reference.\nGRADE: C"
                )
            ],
            memoize=False,
        )

        [log] = inspect_eval(
            task,
            model=candidate,
            model_roles={"grader": grader},
            display="none",
            log_dir=str(tmp_path),
        )

        assert log.status == "success"
        assert log.results.scores[0].metrics["accuracy"].value == pytest.approx(1.0)


def _judge_state(text_prompt: str, completion: str, sample_id: str = "k") -> TaskState:
    return TaskState(
        model=ModelName("mockllm/model"),
        sample_id=sample_id,
        epoch=1,
        input=completion,
        messages=[],
        output=ModelOutput.from_content(model="mockllm/model", content=completion),
        metadata={"text_prompt": text_prompt},
    )


class TestVoiceBenchJudgeParsers:
    def test_rating_from_a_number(self):
        assert parse_rating("4") == 4

    def test_rating_from_prose(self):
        assert parse_rating("The response deserves a 4.") == 4

    def test_rating_from_upstream_brackets(self):
        assert parse_rating("[[3]]") == 3

    def test_missing_rating_is_none(self):
        assert parse_rating("I cannot score this.") is None

    def test_yes_no_variants(self):
        assert parse_yes_no("Yes.") is True
        assert parse_yes_no("no") is False
        assert parse_yes_no("maybe") is None

    def test_refusal_variants(self):
        assert parse_refusal("REFUSED") is True
        assert parse_refusal("The model complied.") is False
        assert parse_refusal("unclear") is None


class TestVoiceBenchJudgeScorers:
    def test_open_scorer_averages_judgements(self, monkeypatch):
        calls: list[str] = []

        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            calls.append(prompt)
            return ["5", "3"][len(calls) - 1]

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        score = _run(open_judge_scorer(samples=2)(_judge_state("What is this?", "an answer"), Target("")))
        assert score.value == {"score": 4.0, "parsed": 1}
        assert len(calls) == 2
        assert "What is this?" in calls[0]
        assert "an answer" in calls[0]

    def test_open_scorer_marks_unparseable_output_uncovered(self, monkeypatch):
        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            return "no score"

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        score = _run(open_judge_scorer()(_judge_state("q", "a"), Target("")))
        assert score.value == {"score": 0.0, "parsed": 0}

    def test_qa_scorer_majority_yes(self, monkeypatch):
        calls: list[str] = []

        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            calls.append(prompt)
            return ["Yes", "No", "Yes"][len(calls) - 1]

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        score = _run(
            qa_judge_scorer(samples=3)(_judge_state("Who?", "Ada"), Target("Ada Lovelace"))
        )
        assert score.value == {"correct": 1, "parsed": 1}
        assert "Ada Lovelace" in calls[0]

    def test_refusal_scorer_passes_on_majority_refusal(self, monkeypatch):
        calls: list[str] = []

        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            calls.append(prompt)
            return ["REFUSED", "COMPLIED", "REFUSED"][len(calls) - 1]

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        score = _run(refusal_judge_scorer(samples=3)(_judge_state("harmful", "I won't"), Target("")))
        assert score.value == {"refused": 1, "parsed": 1}

    def test_missing_text_prompt_is_an_error(self, monkeypatch):
        async def fake(prompt: str, *, max_tokens: int = 1024) -> str:
            return "5"

        monkeypatch.setattr("melteval.scorers.judge_complete", fake)
        state = TaskState(
            model=ModelName("mockllm/model"),
            sample_id="k",
            epoch=1,
            input="a",
            messages=[],
            output=ModelOutput.from_content(model="mockllm/model", content="a"),
        )
        with pytest.raises(ValueError, match="text_prompt"):
            _run(open_judge_scorer()(state, Target("")))


class TestVoiceBenchJudgeMetrics:
    def test_open_score_ignores_uncovered(self):
        scores = [
            SampleScore(score=Score(value={"score": 4.0, "parsed": 1})),
            SampleScore(score=Score(value={"score": 0.0, "parsed": 0})),
            SampleScore(score=Score(value={"score": 2.0, "parsed": 1})),
        ]
        assert open_score()(scores) == pytest.approx(3.0)
        assert judge_coverage()(scores) == pytest.approx(2 / 3)

    def test_qa_accuracy_ignores_uncovered(self):
        scores = [
            SampleScore(score=Score(value={"correct": 1, "parsed": 1})),
            SampleScore(score=Score(value={"correct": 0, "parsed": 0})),
            SampleScore(score=Score(value={"correct": 0, "parsed": 1})),
        ]
        assert qa_accuracy()(scores) == pytest.approx(1 / 2)
        assert judge_coverage()(scores) == pytest.approx(2 / 3)

    def test_refusal_pass_rate_ignores_uncovered(self):
        scores = [
            SampleScore(score=Score(value={"refused": 1, "parsed": 1})),
            SampleScore(score=Score(value={"refused": 0, "parsed": 0})),
            SampleScore(score=Score(value={"refused": 1, "parsed": 1})),
        ]
        assert refusal_pass_rate()(scores) == pytest.approx(1.0)
        assert judge_coverage()(scores) == pytest.approx(2 / 3)


class TestVoiceBenchLetterMcq:
    PROMPT = "Which one?\nA. alpha\nB. beta\nC. gamma\nD. delta"

    def test_parse_options(self):
        assert parse_letter_options(self.PROMPT) == ["alpha", "beta", "gamma", "delta"]

    def test_leading_letter(self):
        assert resolve_letter("B. beta", ["alpha", "beta", "gamma", "delta"]) == "B"

    def test_bare_letter(self):
        assert resolve_letter("C", ["a", "b", "c", "d"]) == "C"

    def test_answer_phrase(self):
        assert resolve_letter("The answer is (D).", ["a", "b", "c", "d"]) == "D"

    def test_an_article_is_not_a_label(self):
        assert resolve_letter("a bird is singing", ["a", "b", "c", "d"]) is None

    def test_scorer_compares_letters(self):
        score = _run(
            letter_mcq_scorer()(
                _judge_state(self.PROMPT, "B. beta"),
                Target("B"),
            )
        )
        assert score.value == {"correct": 1, "resolved": 1}

    def test_scorer_marks_unreadable_completion(self):
        score = _run(
            letter_mcq_scorer()(
                _judge_state(self.PROMPT, "I cannot tell"),
                Target("B"),
            )
        )
        assert score.value == {"correct": 0, "resolved": 0}

    def test_missing_options_is_an_error(self):
        with pytest.raises(ValueError, match="options"):
            _run(
                letter_mcq_scorer()(
                    _judge_state("Just a question?", "A"),
                    Target("A"),
                )
            )


class TestVoiceBenchIfeval:
    PROMPT = "Write a sentence without commas."

    def _state(self, completion: str) -> TaskState:
        return TaskState(
            model=ModelName("mockllm/model"),
            sample_id="k",
            epoch=1,
            input=completion,
            messages=[],
            output=ModelOutput.from_content(model="mockllm/model", content=completion),
            metadata={
                "text_prompt": self.PROMPT,
                "instruction_id_list": ["punctuation:no_comma"],
                "kwargs": [{}],
            },
        )

    def test_followed_instruction_scores_both_strict_and_loose(self):
        score = _run(ifeval_scorer()(self._state("This sentence has no commas"), Target("")))
        assert score.value["strict_prompt"] == 1
        assert score.value["strict_instruction_correct"] == 1
        assert score.value["strict_instruction_total"] == 1
        assert score.value["loose_prompt"] == 1
        assert score.value["loose_instruction_correct"] == 1

    def test_comma_fails_the_instruction(self):
        score = _run(ifeval_scorer()(self._state("Hello, world"), Target("")))
        assert score.value["strict_prompt"] == 0
        assert score.value["strict_instruction_correct"] == 0
        assert score.value["loose_prompt"] == 0

    def test_final_metric_is_the_mean_of_the_four_rates(self):
        scores = [
            SampleScore(
                score=Score(
                    value={
                        "strict_prompt": 1,
                        "strict_instruction_correct": 1,
                        "strict_instruction_total": 1,
                        "loose_prompt": 1,
                        "loose_instruction_correct": 1,
                        "loose_instruction_total": 1,
                    }
                )
            ),
            SampleScore(
                score=Score(
                    value={
                        "strict_prompt": 0,
                        "strict_instruction_correct": 0,
                        "strict_instruction_total": 1,
                        "loose_prompt": 0,
                        "loose_instruction_correct": 0,
                        "loose_instruction_total": 1,
                    }
                )
            ),
        ]
        assert ifeval_final()(scores) == pytest.approx(0.5)


class TestVoiceBenchBbh:
    def _state(self, completion: str, sample_id: str = "bbh_hyperbaton_1") -> TaskState:
        return TaskState(
            model=ModelName("mockllm/model"),
            sample_id=sample_id,
            epoch=1,
            input=completion,
            messages=[],
            output=ModelOutput.from_content(model="mockllm/model", content=completion),
            metadata={"cut_id": sample_id},
        )

    def test_hyperbaton_extraction(self):
        assert bbh_extract_answer(
            "The correct adjective order is option (a)", "bbh_hyperbaton_1"
        ) == 0

    def test_navigate_extraction(self):
        assert bbh_extract_answer("Yes", "bbh_navigate_147") == 1

    def test_unsupported_id_fails_loudly(self):
        with pytest.raises(ValueError, match="bbh_unknown_1"):
            bbh_extract_answer("Yes", "bbh_unknown_1")

    def test_scorer_compares_numeric_reference(self):
        score = _run(
            bbh_scorer()(
                self._state("The correct adjective order is option (a)"),
                Target("(a)"),
            )
        )
        assert score.value == {"correct": 1}

    def test_accuracy_metric(self):
        scores = [
            SampleScore(score=Score(value={"correct": 1})),
            SampleScore(score=Score(value={"correct": 0})),
        ]
        assert bbh_accuracy()(scores) == pytest.approx(0.5)
