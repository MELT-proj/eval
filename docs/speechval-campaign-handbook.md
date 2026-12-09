# Running a speechval evaluation that lands in the worklog and the HF mirror

Audience: collaborators and agent sessions that evaluate a checkpoint or model
and expect the numbers to appear in the SpeechEval dashboard
(https://smurfspeech.germanasca.com) and on the HuggingFace dataset that
feeds it.

Three systems are involved, and they only talk through files on disk:

```
melt-eval (this repo)                      speecheval-worklog (other repo)
scripts/evaluate.py                        worklog/     the dashboard
  writes inspect logs        ──────────▶   scripts/export_hf.py
  under eval-runs/                         export → trim+gzip → manifest → HF dataset
                                               │                     │
                                               ▼                     ▼
                                          dashboard at          VPS: download → restore
                                          eval-runs/             → dashboard reads it
```

There is no database to update and no API to call. **If a log is in the right
place, with the right metadata, in the right campaign folder, everything
downstream picks it up on its own** — the dashboard rescans every 30 s, and
the HF mirror is rebuilt by re-running one command.

This document is the contract: Part 1 says exactly what "the right place" is,
Parts 2–4 say how the dashboard and the mirror read it, Part 5 is the
end-to-end checklist, Part 6 lists the ways this quietly goes wrong.

---

## Part 1 — Producing logs the dashboard can read

### 1.1 Where a campaign lives

Everything starts from **one campaign folder per evaluation config**, directly
under the evaluation root (`$EVAL_ROOT` on artemis is
`/mnt/scratch-artemis/giuseppe/melt-data/eval-runs`):

```
<EVAL_ROOT>/<campaign>/
├── campaign.yaml            # (recommended) the input config; see 5.2
├── config.yaml              # evaluate.py's resolved snapshot — generated, don't edit
├── submissions.jsonl        # one line per job: when, how, SLURM job id
├── packs/                   # pack manifests + slurm stdout (ignored downstream)
├── results/                 # summary.csv / results_long.csv / results.xlsx
│                            #   ⚠ never read by the dashboard or the export
└── logs/
    └── <model-entry-name>/            # 2.2 / 3.3: the model's identity
        └── <benchmark-name>/          # 3.3: the suite's benchmark id, e.g. fleurs24-st-xen-dev
            └── <task>-<dataset_id>/   # the slice, e.g. st-fleurs-bg_en-dev
                └── <timestamp>_speech-<task>-<slice>_<rand>.json    # one inspect log
```

The `logs/<model>/<benchmark>/<slice>/` shape is written by
`scripts/evaluate.py` (`log_dir = log_root / name / bench["name"] / sname`,
around line 361) and is what both the dashboard (`worklog/scanner.py`,
`_path_parts`) and the exporter (`worklog/export.py`) expect. Each
`inspect eval` invocation is one log file. Several attempts for the same
slice = several files; see the duplicate rule in 2.4.

### 1.2 The six metadata keys (written by `evaluate.py`, not by hand)

`scripts/evaluate.py` passes these to every job (lines 351–359):

| key (`eval.metadata.…`) | value | used for |
|---|---|---|
| `melteval_campaign` | the config's `name:` | campaign identity (falls back to the folder name) |
| `melteval_model` | the model entry's `name:` | **the model's identity everywhere** — matrix row, trends, dedupe |
| `melteval_benchmark` | the suite's `- name:` | which matrix column (family) the slice belongs to |
| `melteval_slice` | `<task>-<dataset_id>[-<lang>]` | the slice identity inside the benchmark |
| `melteval_task` | `asr` / `st` / `audio_mcq` / `audio_chat` / `chunked_*` | which table and headline metric |
| `melteval_post_scorers` | comma-joined scorer names, only when declared | whether a metric is *expected* (the `…` cell) |

A log without `melteval_*` metadata can still be read if its inspect task is
named `speech-<task>-…`, but **don't rely on that**: `evaluate.py` always
writes the metadata, so the safe rule is *produce logs with `evaluate.py`*.

### 1.3 Log format: JSON, not `.eval`

Both readers glob only **`*.json`** (`worklog/scanner.py:iter_log_paths`,
`worklog/export.py:export_tree`). `evaluate.py` defaults to
`log_format: json` (line 245) — keep it. A campaign run with
`log_format: eval` produces `.eval` files that are **invisible** to the
dashboard and the export.

### 1.4 Naming conventions

**Campaign folder.** The dashboard only scans campaign folders matching
`include:` in `worklog.yaml` — currently `["speechval-*"]`. A folder named
`fondue-anneal` is silently ignored; `speechval-fondue-anneal-synth` works.
Keep the config's `name:` equal to the folder's last path component (that is
what `melteval_campaign` records, and how humans find the run).

**Model entry name** (the `- name:` under `models:`). This is the string the
dashboard shows and keys on, *not* the checkpoint path in `model:`. Rules:

- it must end in `-step-<N>` with an integer `N` for the checkpoint to appear
  on the **trends** page (`<base>-step-<N>` is parsed by
  `worklog/views.py:checkpoint_of`, regex `^(?P<base>.+)-step-(?P<step>\d+)$`);
- `base` is what groups a series over steps. Use one base per training
  lineage, e.g. `fondue-step-55000`, `fondue-step-56000`;
- **two runs that share step numbers must not share a base**: step N of the
  synth and no-synth anneal families is a different model, so the entries are
  `fondue-anneal-synth-step-61000` and `fondue-anneal-nosynth-step-61000`;
- the matrix row group (Baselines / MELT / SMURF / Other) comes from the
  `model:` value's prefix (`melt/…` → MELT, `melt/hf/…` → Baselines,
  `smurf/…` → SMURF; `worklog/scanner.py:model_family`), so the entry name is
  free but should still be recognisable.

**Benchmark name** (the `- name:` of a benchmark in the suite, e.g.
`fleurs24-st-xen-dev`). The dashboard matches a slice to a matrix column by
*this id plus direction*, not by dataset id: it must be listed in a
`families[].benchmarks` (validation column) or `test_benchmarks` entry in
`worklog.yaml`. An unknown id does not vanish — it shows under
**Unclassified** with its log path — but it gets no column.

**Slice folder** = `<task>-<dataset_id>[-<lang>]` (`scripts/evaluate.py:
slice_name`), e.g. `st-fleurs-bg_en-dev`, `asr-voxpopuli-de-dev`.

**Direction / languages** for ST are read, in order, from the first sample's
metadata (`src_lang`/`tgt_lang`), then from a `-<src>_<tgt>` suffix on the
dataset or slice id (`worklog/scanner.py:parse_pair`). `xen` = into English,
`enx` = out of English. ASR logs get a `lang` from the job's `lang=` or the
sample metadata; ST logs deliberately do not (their `lang` would be the
target and would collapse an X→en heatmap into one column).

**Metric names.** Inline metrics written by the scorers are
`corpus_wer_raw`, `corpus_wer_extracted`, `corpus_cer_raw`, `corpus_bleu`,
`corpus_chrf`, `corpus_spbleu`, and post-hoc `metricx`, `comet`; MCQ uses
`choice_accuracy` and `unresolved_rate`. `worklog.yaml:metrics` gives each a
display label and `lower:` direction, and `headline:` picks the matrix cell
per task (`asr: corpus_wer_raw`, `st: corpus_bleu`, `audio_mcq:
choice_accuracy`; the trends page defaults ST to `metricx`). **A metric key
not registered in `metrics:` has no label/direction and no headline slot** —
add it there (config only, no code). If two scorers emit the same metric name
the scanner namespaces both (`<scorer>.<metric>`), so prefer unique names.

**Post-hoc scorers.** Declaring `post_scorers:` on a slice (as the speechval
suite does for MetricX) makes `evaluate.py` record
`melteval_post_scorers`; until `evaluate.py score` has actually run, the
dashboard shows the cell as **`…` (pending)** instead of hiding the gap. If a
metric cannot run at a site, `skip_post_scorers:` in the config removes it
from the declaration too, so the cell just shows the inline headline.

---

## Part 2 — How the dashboard decides what to show

### 2.1 What it accepts, what it ignores

| rule | consequence |
|---|---|
| campaign folder must match `include:` (`speechval-*`) | other folder names never appear |
| only `*.json` under the campaign is read | `.eval` logs invisible |
| `ignore:` globs prune paths: `**/smoke-limit*/**`, `**/smoke/**`, `**/packs/**` | smoke tests and pack manifests never count |
| a log is "speech" if it has `eval.metadata.melteval_*` (or a `speech-*` task) | other inspect logs are skipped |
| `results/*.csv`, `config.yaml`, `submissions.jsonl` are never read | the Excel report is not a source of truth |
| a log that is not stable while read (mtime/size changed) is retried next scan | half-written logs simply appear later |
| a log over 256 MB is refused by the inspector page | very large logs show a clear error, not a crash |

### 2.2 The model is the entry name

`melteval_model` is what the matrix, the drill-down and the trends page show.
The `model:` checkpoint path only decides the group (MELT/baseline/SMURF).
Renaming an entry makes a new row and a new trend base; if you must rename,
either keep the old logs or accept a split series.

### 2.3 What a cell means

- the matrix cell is the **macro average of the per-slice values** for that
  model × family (or sample-weighted with `aggregate: weighted`), labelled
  `scored/present`;
- the drill-down lists the per-slice corpus figures — **those are the numbers
  to quote**;
- `–` nothing ran, `…` slices scored but their post scorer has not run,
  `*` only part of the family is scored.

### 2.4 Duplicates: newest success wins

The cache keys one slice to one winning run: **the newest successful log
wins** (`worklog/store.py`, mirroring `scripts/evaluate.py`); failed runs stay
visible in the run feed but do not win. Re-running a slice is therefore safe
and is how a bad generation gets superseded. A slice with only a failed log
shows as a failure, never as a number.

### 2.5 Trends need steps

Only models whose name ends in `-step-<N>` (or the bare form `step-<N>`) are
placed on the trends page, on the line whose `trends.lineages[].match` regex
matches the entry name (first match wins; an unmatched name still gets a
derived line). See 4.4 for the two-families-one-step collision this causes.

---

## Part 3 — Adding things without touching code

All four of these are `worklog.yaml` edits (in the worklog repo), not code:

| you added… | what to edit |
|---|---|
| a new campaign | nothing — drop the folder under a root and let `include` match it |
| a new benchmark (new suite id) | add the `- name:` id to a `families[].benchmarks` entry (validation) or to `test_benchmarks` (test only). If the id carries both directions (EuroparlST style), set `direction: xen` / `enx` on the two family entries |
| a new metric | add it under `metrics:` with `label:` and `lower:`, and use it in `headline:` if it should be the matrix cell |
| a new model lineage | add a `trends.lineages` entry `{id, name, match: "^prefix"}` |

---

## Part 4 — Exporting the logs to HuggingFace

### 4.1 What the exporter reads

`scripts/export_hf.py export` uses the worklog's own `roots`, `include` and
`ignore` (or `--root/--include/--ignore`), so **whatever the dashboard reads
is exactly what gets exported**. It walks each campaign folder and mirrors
every `*.json` under it.

### 4.2 What it produces (the trim policy)

It does **not** re-score or restructure anything. Per log it:

- keeps **every top-level key** (`eval` metadata, `results`, `stats`,
  `status`, …);
- keeps each sample's `input`, `target`, `output`, `scores`, `messages`,
  `metadata` (and `error`, capped at 2,000 chars by default);
- drops only the four keys `events`, `events_data`, `attachments`, `history`
  (`worklog/export.py:DROP_SAMPLE_KEYS`);
- gzips with `mtime=0` (byte-reproducible) and records a sha256.

Resulting mirror (~1–2 % of the raw tree):

```
<out>/
├── manifest.json      # format version, created, source root, include/ignore,
│                      # trim policy, skipped symlinks, per-file path/gz/sha256/bytes, totals
├── README.md          # generated dataset card (what this is, counts, how to restore)
└── data/<campaign>/logs/…/<log>.json.gz
```

Caveats worth knowing:

- **campaign folders that are symlinks are skipped** unless `--follow-links`
  (the skipped names are listed in the manifest and printed);
- a log that is not valid JSON (still being written) is skipped for this
  export and left out of the manifest — re-run the export later;
- re-running `export` **prunes** mirror files whose source log disappeared, so
  the local mirror always matches the source tree. Uploading does **not**
  delete the corresponding files in the HF repo — stale remote files stay
  until someone removes them by hand.

### 4.3 Build, verify, upload

```bash
cd ~/melt-proj/speecheval-worklog          # the worklog repo
uv pip install huggingface_hub             # only needed for upload/download

python scripts/export_hf.py export  --out /mnt/scratch-artemis/giuseppe/worklog-hf/export
python scripts/export_hf.py verify  --dir /mnt/scratch-artemis/giuseppe/worklog-hf/export
python scripts/export_hf.py upload  --out /mnt/scratch-artemis/giuseppe/worklog-hf/export \
                                    --repo <user>/<dataset>   # HF_TOKEN from the env
# optional: --dry-run (list what would upload), --private
```

Upload creates the dataset repo if needed, writes `manifest.json` and
`README.md`, then commits **one campaign folder at a time** — so an
interrupted upload resumes over what already landed. Re-uploading is
incremental per file (HF dedupes by hash).

### 4.4 Multiple roots

`export --root A --root B` writes one nested mirror per root
(`<out>/<root name>/…`, each with its own manifest). Upload each nested
directory separately (`--out <out>/<root name>`); `download` restores one
dataset repo at a time.

### 4.5 Restoring on the serving machine

```bash
python scripts/export_hf.py download --repo <user>/<dataset> \
    --dest /home/giuseppe/melt-data        # one level ABOVE the data root
```

It snapshot-downloads, verifies every sha256 against the manifest, and
restores plain `.json` logs to `<dest>/<root name>/<campaign>/logs/…` (the
mirror keeps the original root's name, e.g. `eval-runs`). Point that server's
`worklog.yaml` `roots:` at `<dest>/<root name>`; the dashboard rebuilds its
own SQLite cache and sample digests, so **never copy those between machines**.
`--dest /home/giuseppe/melt-data/eval-runs` would wrongly nest
`eval-runs/eval-runs/`.

---

## Part 5 — End-to-end checklist for a new checkpoint

### 5.1 Environment (artemis)

- venv `/mnt/scratch-artemis/giuseppe/venvs/melteval` (`inspect_ai` +
  `melt-proj` + `lhotse`); metrics venv `.../venvs/metrics-eval` for MetricX;
- frozen sets exported by `infra/sites/artemis.sh`; if a suite slice reports
  an unset env var, the frozen set is missing — see `docs/speechval.md`;
- GPU work only through SLURM (`--site artemis`); never on the login shell.

### 5.2 Write the campaign config

One config per campaign under `configs/eval/` in this repo, e.g.
`configs/eval/speechval-fondue-anneal-synth.yaml`:

```yaml
name: speechval-fondue-anneal-synth          # == folder name under $EVAL_ROOT
output_dir: ${EVAL_ROOT}/speechval-fondue-anneal-synth
models:
  - name: fondue-anneal-synth-step-56000     # identity + step, see 1.4
    model: melt//mnt/scratch-nyx/giuseppe/fondue-anneal-keep/checkpoint-56000
    venv: /mnt/scratch-artemis/giuseppe/melt-data/pyextras/melt-main/activate
    args: [ -M, batch_size=8, ... ]          # checkpoint's own eval format, see AGENTS.md
benchmarks: configs/eval/suites/speechval-dev.yaml   # the shared suite: use it, don't copy it
skip: [ … ]                                  # slices the frozen sets do not cover
pack: {time: "03:00:00", max_slices: 200, gpus: 1}
```

Rules that are easy to get wrong: prompt format must match the checkpoint's
training format (never default silently), one prompt path per model family,
and a benchmark that is shared between campaigns is always referenced as the
suite file, never copied.

### 5.3 Run it

```bash
python scripts/evaluate.py plan   configs/eval/<campaign>.yaml --site artemis
python scripts/evaluate.py run    configs/eval/<campaign>.yaml --site artemis --wait
python scripts/evaluate.py status configs/eval/<campaign>.yaml --site artemis
# fix whatever failed, then run again: only slices without a successful log start
python scripts/evaluate.py score  configs/eval/<campaign>.yaml --site artemis --wait   # MetricX etc.
```

With packs (whole-node sites) or `scripts/fondue_checkpoint.sh` for a Fondue
checkpoint, the same three phases go out as sub-4 h packs; see
`docs/running-evaluations.md`. A finished speechval-dev model is **148
successful logs** (170 slices − 22 not covered by the frozen sets).

### 5.4 Verify before exporting

```bash
python scripts/evaluate.py status <config> --site artemis        # expect "148 done" per model
python - <<'PY'                                                   # optional: MetricX present
import glob, json
for p in glob.glob("<EVAL_ROOT>/<campaign>/logs/*/fleurs24-st-xen-dev/*/*.json"):
    d = json.load(open(p)); print(p.split("/logs/")[1].split("/")[0],
        [s["name"] for s in d["results"]["scores"]])
PY
```

Check: `status: success` logs, `metricx_scorer` present on ST slices (or the
cell will show `…`), and the model names carry `-step-<N>` and their family
prefix.

### 5.5 Publish

```bash
cd ~/melt-proj/speecheval-worklog
python scripts/export_hf.py export --out /mnt/scratch-artemis/giuseppe/worklog-hf/export
python scripts/export_hf.py verify --dir /mnt/scratch-artemis/giuseppe/worklog-hf/export
HF_TOKEN=… python scripts/export_hf.py upload --out …/export --repo <user>/<dataset>
```

The dashboard on artemis (when running) sees the campaign within one rescan
(30 s); the VPS sees it after `download` restores the updated mirror (re-run
download and the app's 30 s rescan; nothing needs a restart).

---

## Part 6 — Failure modes, and what they look like

| symptom in the dashboard | cause | fix |
|---|---|---|
| campaign absent entirely | folder name does not match `include:` (`speechval-*`), or it lives outside a configured `roots` entry | rename folder / fix `worklog.yaml` |
| campaign absent although named right | campaign folder is a **symlink** (export skips; dashboard still reads it locally) | `--follow-links` on export, or make it a real folder |
| slice under **Unclassified** | the suite's benchmark `- name:` is not in any `families[].benchmarks` / `test_benchmarks` | add the id in `worklog.yaml` (3.1) |
| cell shows `…` | post scorer declared but not run (MetricX, COMET) | `evaluate.py score`, then rescan |
| cell shows `–` | nothing ran for that model/family | check `status`, then `run` again |
| cell shows `*` | only part of the family's slices scored | check the missing slices in the drill-down |
| a number looks stale after a re-run | newest **successful** log wins; a failed re-run does not replace | inspect the run feed, re-run, confirm `success` |
| model missing from the trends page | entry name lacks `-step-<N>` | rename entries (new row) or accept no trend |
| two series merged on one trend line at the same step | both entry bases match one configured lineage and share step numbers (e.g. synth/no-synth anneals, both `^fondue`) | give each family its own `trends.lineages` entry (`match: "^fondue-anneal-synth"`, `…-nosynth`), first-match-wins |
| logs exist but export count is short | unparseable/half-written JSON skipped; `.eval` logs never read | re-run export later; keep `log_format: json` |
| HF has campaigns the source no longer has | upload never deletes | remove those files/directories in the HF repo by hand |
| inspector refuses a log | >256 MB | expected; drill into the raw file instead |
| restored tree nests `eval-runs/eval-runs/` | `--dest` pointed at the data root instead of one level above | re-run with `--dest <parent>` |

---

## Appendix — where the truth lives

| question | source |
|---|---|
| what a log must contain, how it is classified | `speecheval-worklog/worklog/scanner.py` |
| matrix families, metrics, headlines, trend lineages, include/ignore | `speecheval-worklog/worklog.yaml` |
| trim policy, manifest, upload/download mechanics | `speecheval-worklog/worklog/export.py`, `scripts/export_hf.py` |
| CLI for export/verify/upload/download | `python scripts/export_hf.py --help` |
| where logs are written and which metadata they carry | `melt-eval/scripts/evaluate.py` (lines ~245, ~351–367) |
| the benchmark ids and slices of the suite | `melt-eval/configs/eval/suites/speechval-dev.yaml` |
| frozen sets, per-machine paths, sample counts | `melt-eval/docs/speechval.md` |
| running models × benchmarks, packs, sites | `melt-eval/docs/running-evaluations.md` |
| restoring the mirror on the VPS | `speecheval-worklog/docs/pull-results-from-hf.md` |

As of 2026-12-09 the mirror on HF holds the earlier speechval campaigns
(base
models, SMURF, Fondue constant phase), `speechval-fondue` (7 constant-phase
checkpoints) and the two anneal families
`speechval-fondue-anneal-{synth,nosynth}` (9 + 8 checkpoints, each 148 logs,
MetricX-scored). The two anneal families share step numbers and are therefore
named `fondue-anneal-synth-step-<N>` / `fondue-anneal-nosynth-step-<N>`: to
see them as two lines on the trends page, add both lineages (Part 6, row 8)
before the generic `^fondue` one.
