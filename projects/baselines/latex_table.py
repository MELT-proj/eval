"""LaTeX table of every baseline on every speechval benchmark.

    python projects/baselines/latex_table.py \\
        --log-root /scratch/calvo/eval-runs/speechval-test-baselines/logs \\
        --out     /scratch/calvo/eval-runs/speechval-test-baselines/results

    # keep it current while a campaign runs
    python projects/baselines/latex_table.py ... --watch 60
"""

from __future__ import annotations

import argparse
import fnmatch
import logging
import re
import time
from pathlib import Path

import pandas as pd
import yaml
from inspect_ai.log import read_eval_log  # type: ignore


logger = logging.getLogger(__name__)

#: Task sections, in table order, with the metric their cells carry.
TASK_NOTES = {
    "ASR": r"WER (\%), lower is better",
    "ST": r"BLEU, higher is better",
    "SQA/SLU": r"higher is better",
}

#: Benchmarks in table order: (task, display name, unit, benchmark-name prefix).
BENCHMARKS: list[tuple[str, str, str, str]] = [
    ("ASR", "LibriSpeech test-clean", "WER (%)", "librispeech-test-clean"),
    ("ASR", "LibriSpeech test-other", "WER (%)", "librispeech-test-other"),
    ("ASR", "VoxPopuli", "WER (%)", "voxpopuli-test"),
    ("ASR", "MLS", "WER (%)", "mls-test"),
    ("ASR", "FLEURS", "WER (%)", "fleurs24-asr-test"),
    ("ASR", "MCIF", "WER (%)", "mcif-asr"),
    ("ST", "FLEURS X$\\to$en", "BLEU", "fleurs24-st-xen-test"),
    ("ST", "FLEURS en$\\to$X", "BLEU", "fleurs24-st-enx-test"),
    ("ST", "CoVoST X$\\to$en", "BLEU", "covost2-xen-test"),
    ("ST", "CoVoST en$\\to$X", "BLEU", "covost2-enx-test"),
    ("ST", "Europarl X$\\to$en", "BLEU", "europarl-st-xen-test"),
    ("ST", "Europarl en$\\to$X", "BLEU", "europarl-st-enx-test"),
    ("ST", "Europarl multilingual", "BLEU", "europarl-st-multilingual-test"),
    ("ST", "MCIF", "BLEU", "mcif-st"),
    ("SQA/SLU", "MCIF SFP", "BERTScore", "mcif-sfp"),
    ("SQA/SLU", "AIR-Bench Chat (speech)", "score", "air-bench-chat-speech"),
    ("SQA/SLU", "VoiceBench", "acc.", "voicebench-programmatic"),
]

#: Column order and short labels. A model outside this map keeps its log name.
MODEL_LABELS = {
    "qwen2-audio-7b-instruct": "Qwen2",
    "qwen3-omni-30b-a3b-instruct": "Qwen3",
    "whisper-large-v3": "Whisper",
    "desta2.5-audio": "DeSTA",
    "apertus-1.5-8b": "Apertus",
    "gemma-4-e4b-it": "Gemma-E4B",
    "gemma-4-12b-it": "Gemma-12B",
    "phi-4-multimodal-instruct": "Phi-4",
    "cohere-transcribe": "Cohere",
    "canary-1b-v2": "Canary",
    "voxtral-mini-3b": "Voxtral",
    "azeros": "AZeroS",
}


def latex_escape(text: str) -> str:
    """Escape the characters LaTeX treats specially in text mode."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _headline(task: str, dataset_id: str, metrics: dict[str, float]) -> str | None:
    """The metric a cell shows for one log, or None if it has not been computed."""
    candidates: list[str]
    if task == "asr":
        candidates = ["corpus_wer_raw", "corpus_wer_extracted"]
    elif task == "st":
        candidates = ["corpus_bleu"]
    elif task == "chunked_asr":
        candidates = [f"wer_{dataset_id}", "corpus_wer_raw"]
    elif task == "chunked_st":
        candidates = [f"bleu_{dataset_id}", "corpus_bleu"]
    elif task == "audio_chat":
        candidates = ["accuracy", "official_bertscore"]
    elif task == "voicebench_mcq":
        candidates = ["choice_accuracy"]
    elif task == "voicebench_bbh":
        candidates = ["bbh_accuracy"]
    else:
        candidates = []
    for name in candidates:
        if name in metrics and metrics[name] is not None:
            return name
    return None


def read_logs(root: Path) -> pd.DataFrame:
    """One row per successful log (newest per model/benchmark/slice), header-only."""
    rows = []
    for path in sorted([*root.rglob("*.eval"), *root.rglob("*.json")]):
        if path.name == "logs.json":
            continue
        try:
            log = read_eval_log(str(path), header_only=True)
        except Exception as exc:  # noqa: BLE001 - not every .json is a log
            logger.debug("skipping unreadable %s: %s", path, exc)
            continue
        if log.status != "success":
            continue
        meta = log.eval.metadata or {}
        task_args = log.eval.task_args or {}
        rows.append(
            {
                "model": meta.get("melteval_model") or log.eval.model,
                "benchmark": meta.get("melteval_benchmark") or "",
                "slice": meta.get("melteval_slice") or "",
                "task": str(meta.get("melteval_task") or task_args.get("task_filter") or ""),
                "dataset_id": str(task_args.get("dataset_id") or ""),
                "lang": str(task_args.get("lang") or ""),
                "created": log.eval.created,
                "mtime": path.stat().st_mtime_ns,
                "metrics": {
                    name: metric.value
                    for score in (log.results.scores if log.results else [])
                    for name, metric in score.metrics.items()
                },
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).sort_values(["created", "mtime"])
    return frame.drop_duplicates(["model", "benchmark", "slice"], keep="last")


def _number(value: float | None, unit: str) -> str:
    """Format one cell; WER becomes a percentage, missing values stay ``--``."""
    if value is None or pd.isna(value):
        return "--"
    if unit == "WER (%)":
        return f"{100 * float(value):.1f}"
    if unit in ("BLEU", "BERTScore", "score"):
        return f"{float(value):.2f}"
    return f"{float(value):.3f}"


def row_label(benchmark: str, slice_name: str, dataset_id: str) -> str:
    """The language, direction or track a row stands for, e.g. ``de$\\to$en``."""
    if benchmark.startswith("librispeech"):
        return "test"
    if benchmark == "voxpopuli-test":
        return dataset_id.removeprefix("voxpopuli-")
    if benchmark in ("mls-test", "fleurs24-asr-test"):
        return slice_name.removeprefix("asr-")
    pair = re.search(r"(?:fleurs|covost2|europarl-st)-([a-z]{2})_([a-z]{2})$", dataset_id)
    if pair:
        return f"{pair.group(1)}$\\to${pair.group(2)}"
    if benchmark == "air-bench-chat-speech":
        return "speech"
    if benchmark.startswith("mcif"):
        return dataset_id.removeprefix("mcif-")
    if benchmark == "voicebench-programmatic":
        return dataset_id.removeprefix("voicebench-")
    return slice_name or dataset_id


def _columns(frame: pd.DataFrame) -> list[str]:
    """Models in the curated order, then any extras alphabetically."""
    present = list(dict.fromkeys(frame["model"]))
    known = [model for model in MODEL_LABELS if model in present]
    return known + sorted(model for model in present if model not in MODEL_LABELS)


def _cells(frame: pd.DataFrame) -> dict[tuple[str, str, str], float]:
    """``(model, benchmark, slice) -> raw headline value``."""
    cells: dict[tuple[str, str, str], float] = {}
    for row in frame.to_dict("records"):
        name = _headline(row["task"], row["dataset_id"], row["metrics"])
        if name is not None:
            cells[(row["model"], row["benchmark"], row["slice"])] = float(row["metrics"][name])
    return cells


def mark_best(values: list[str], unit: str) -> list[str]:
    """Bold the best displayed value in a row: lowest WER, highest everything else."""
    numeric = [(index, float(value)) for index, value in enumerate(values) if value not in ("--", "n/a")]
    if not numeric:
        return values
    best = min(value for _index, value in numeric) if unit == "WER (%)" else max(value for _index, value in numeric)
    return [
        r"\textbf{" + value + "}" if value not in ("--", "n/a") and float(value) == best else value for value in values
    ]


def skipped_by(patterns: list[str], benchmark: str, dataset_id: str | None) -> bool:
    """Whether a ``skip:`` list excludes a slice, matching benchmark name or dataset_id."""
    names = [benchmark, dataset_id] if dataset_id else [benchmark]
    return any(fnmatch.fnmatch(name, pattern) for name in names for pattern in patterns)


class Coverage:
    """Which (model, benchmark, slice) combinations a campaign's config actually runs.

    Reads the expanded ``config.yaml`` that ``evaluate.py run`` leaves in the
    campaign folder and applies the same two rules as its planner: a ``skip``
    pattern (config or model) and a model's ``languages`` list for a slice that
    declares a ``lang``. A slice outside them is ``n/a`` in the table, not
    ``--``: the difference between "this model cannot do it" and "not run yet".
    """

    def __init__(self, config: dict) -> None:
        self.models = {model["name"]: model for model in config.get("models", [])}
        self.config_skip = list(config.get("skip", []))
        self.slices: dict[str, dict[tuple[str, str], dict]] = {}
        for bench in config.get("benchmarks", []):
            for slice_cfg in bench.get("slices", []):
                key = ("lang", slice_cfg["lang"]) if slice_cfg.get("lang") else ("id", slice_cfg.get("dataset_id", ""))
                self.slices.setdefault(bench["name"], {})[key] = slice_cfg

    def supported(self, model: str, benchmark: str, dataset_id: str, lang: str) -> bool | None:
        """``False`` if the campaign deliberately excludes the cell, ``True`` if it runs it, ``None`` if unknown."""
        model_cfg = self.models.get(model)
        slices = self.slices.get(benchmark)
        if model_cfg is None or slices is None:
            return None
        key = ("lang", lang) if ("lang", lang) in slices else ("id", dataset_id)
        slice_cfg = slices.get(key)
        if slice_cfg is None:
            return None
        excluded = self.config_skip + list(model_cfg.get("skip", []))
        if skipped_by(excluded, benchmark, slice_cfg.get("dataset_id")):
            return False
        languages = model_cfg.get("languages") or []
        return not (slice_cfg.get("lang") and languages and slice_cfg["lang"] not in languages)


def paper_table(
    frame: pd.DataFrame, cells: dict[tuple[str, str, str], float], coverage: Coverage | None = None
) -> str:
    """The single ``longtable``: task, benchmark, language rows; one column per model."""
    columns = _columns(frame)
    header = " & ".join(["Language / direction"] + [latex_escape(MODEL_LABELS.get(m, m)) for m in columns])
    lines = [
        "% generated by projects/baselines/latex_table.py -- do not edit",
        r"\begingroup",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{longtable}{@{}l" + "r" * len(columns) + r"@{}}",
        r"\caption{Baselines on the speechval test suite. ASR is raw corpus WER (\%), "
        r"ST is corpus BLEU; higher is better except for WER. The best value in each "
        r"row is in bold (ties included). ``--'' means not run or not scored yet; "
        r"``n/a'' means the model does not support that language or task.}\label{tab:speechval}\\",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for task in ("ASR", "ST", "SQA/SLU"):
        benchmarks = [entry for entry in BENCHMARKS if entry[0] == task]
        lines.append(
            r"\multicolumn{"
            + str(len(columns) + 1)
            + r"}{l}{\textbf{"
            + task
            + r"} \textit{("
            + TASK_NOTES[task]
            + r")}} \\"
        )
        for _task, label, unit, prefix in benchmarks:
            hits = frame[frame["benchmark"] == prefix]
            if hits.empty:
                continue
            lines.append(r"\addlinespace[2pt]")
            lines.append(
                r"\multicolumn{"
                + str(len(columns) + 1)
                + r"}{l}{\quad\textit{"
                + label
                + r"} ("
                + latex_escape(unit)
                + r")} \\"
            )
            keys = sorted(
                {(row["slice"], row["dataset_id"]) for row in hits.to_dict("records")},
                key=lambda item: row_label(prefix, item[0], item[1]),
            )
            for slice_name, dataset_id in keys:
                row_lang = next(
                    (
                        str(row.get("lang", ""))
                        for row in hits.to_dict("records")
                        if row["slice"] == slice_name and row["dataset_id"] == dataset_id
                    ),
                    "",
                )
                values = []
                for model in columns:
                    if coverage is not None and coverage.supported(model, prefix, dataset_id, row_lang) is False:
                        # The config says this slice is not run for this model
                        # (`skip:` or its `languages:` list). That rule wins over a
                        # stray log -- e.g. a language beyond Voxtral's eight --
                        # so the cell reads `n/a`, not a number nobody should compare.
                        values.append("n/a")
                    elif (model, prefix, slice_name) in cells:
                        values.append(_number(cells[(model, prefix, slice_name)], unit))
                    else:
                        values.append("--")
                lines.append(
                    row_label(prefix, slice_name, dataset_id) + " & " + " & ".join(mark_best(values, unit)) + r" \\"
                )
        lines.append(r"\addlinespace[4pt]")
    lines += [r"\end{longtable}", r"\endgroup", ""]
    return "\n".join(lines)


def build(log_root: Path, out: Path, include: set[str], exclude: set[str], config_path: Path | None) -> Path:
    """Read *log_root* and write the single ``table.tex`` into *out*."""
    frame = read_logs(log_root)
    if frame.empty:
        raise SystemExit(f"No successful logs under {log_root}.")
    if include:
        frame = frame[frame["model"].isin(include)]
    if exclude:
        frame = frame[~frame["model"].isin(exclude)]
    out.mkdir(parents=True, exist_ok=True)
    coverage = None
    if config_path is not None and config_path.exists():
        coverage = Coverage(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    path = out / "table.tex"
    path.write_text(paper_table(frame, _cells(frame), coverage), encoding="utf-8")
    return path


def signature(root: Path) -> tuple[int, int]:
    """Cheap fingerprint of the log tree: number of files and newest mtime."""
    paths = [*root.rglob("*.eval"), *root.rglob("*.json")]
    return len(paths), max((p.stat().st_mtime_ns for p in paths), default=0)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, then build once or (with ``--watch``) whenever the logs change."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-root", type=Path, required=True, help="Campaign logs directory (logs/).")
    parser.add_argument("--out", type=Path, help="Output directory (default: <log-root>/../results).")
    parser.add_argument("--models", nargs="*", help="Only these model names (default: every model in the logs).")
    parser.add_argument("--exclude", nargs="*", default=[], help="Model names to leave out (external runs).")
    parser.add_argument("--config", type=Path, help="Campaign config.yaml (default: <out>/../config.yaml).")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="Refresh whenever a log appears or changes.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = args.out or args.log_root.parent / "results"
    config_path = args.config or (out.parent / "config.yaml")
    include = set(args.models or [])
    exclude = set(args.exclude)

    if not args.watch:
        print(f"wrote {build(args.log_root, out, include, exclude, config_path)}")
        return

    previous = None
    while True:
        current = signature(args.log_root)
        if current != previous:
            try:
                logger.info(
                    "refreshed %s (%d logs)",
                    build(args.log_root, out, include, exclude, config_path),
                    current[0],
                )
            except SystemExit as exc:
                logger.info("%s", exc)
            previous = current
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
