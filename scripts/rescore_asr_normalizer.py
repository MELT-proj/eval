"""Re-score finished ASR logs whose normalizer is not the one their suite slice now asks for.   """

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from evaluate import load_config, slice_name  # noqa: E402


def wanted_normalizer(slice_cfg: dict) -> str:
    """The normalizer a slice asks for: its ``-T normalizer=...``, else the scorer default ``basic``."""
    args = [str(a) for a in slice_cfg.get("args") or []]
    for flag, value in zip(args, args[1:]):
        if flag == "-T" and value.startswith("normalizer="):
            return value.split("=", 1)[1]
    return "basic"


def recorded_normalizer(log_path: Path) -> tuple[str, str | None]:
    """A log's status and the normalizer its ``asr_scorer`` ran with (``None`` if it has no such score)."""
    from inspect_ai.log import read_eval_log

    log = read_eval_log(str(log_path), header_only=True)
    for score in (log.results.scores if log.results else []):
        if score.name == "asr_scorer":
            return log.status, (score.params or {}).get("normalizer", "basic")
    return log.status, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", help="Output folder, instead of the config's output_dir.")
    parser.add_argument("--apply", action="store_true", help="Re-score (default: only list what would change).")
    args = parser.parse_args()

    config = load_config(args.config, args.out)
    logs = config["_output_dir"] / "logs"
    backup = config["_output_dir"] / "logs-before-renormalize"
    inspect = Path(sys.executable).parent / "inspect"

    todo = []
    for bench in config["benchmarks"]:
        for slice_cfg in bench["slices"]:
            if slice_cfg["task"] != "asr":
                continue
            want = wanted_normalizer(slice_cfg)
            for log_path in sorted(logs.glob(f"*/{bench['name']}/{slice_name(slice_cfg)}/*.json")):
                status, have = recorded_normalizer(log_path)
                if status != "success" or have is None:
                    continue
                if have != want:
                    todo.append((log_path, have, want))
                    print(f"{have:>14} -> {want:<14} {log_path.relative_to(logs)}")
    print(f"{len(todo)} log(s) to re-score")
    if not args.apply:
        return

    for log_path, _, want in todo:
        copy = backup / log_path.relative_to(logs)
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            shutil.copy2(log_path, copy)
        subprocess.run(
            [str(inspect), "score", str(log_path), "--scorer", f"{REPO}/melteval/scorers.py@asr_scorer",
             "-S", f"normalizer={want}", "--action", "overwrite", "--overwrite"],
            check=True, cwd=REPO,
        )
        status, have = recorded_normalizer(log_path)
        print(f"{'ok' if have == want else 'FAILED'}  {log_path.relative_to(logs)} ({have})")
    print(f"originals kept in {backup}")


if __name__ == "__main__":
    main()
