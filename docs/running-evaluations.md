# Running evaluations: models × benchmarks

One command evaluates a list of models on a list of benchmarks and puts every result in one folder:

```bash
python scripts/evaluate.py run configs/eval/speechval-canary.yaml --site artemis --wait
```

## 1. Naming a model

Models are named like any inspect model, `<provider>/<model>`. The provider is
who runs it:

| `model:`              | What runs                                       | Prompt path (`-T prompt_style`) |
| ----------------------- | ----------------------------------------------- | --------------------------------- |
| `melt/<checkpoint>`   | a MELT checkpoint, MELT's`generate()`         | `melt`                          |
| `melt/hf/qwen2_audio` | Qwen2-Audio-7B-Instruct, transformers           | `hf`                            |
| `melt/hf/qwen3_omni`  | Qwen3-Omni-30B-A3B-Instruct, transformers       | `hf`                            |
| `melt/hf/whisper`     | Whisper large-v3 (ignores the instruction)      | `hf`                            |
| `melt/hf/desta25`     | DeSTA2.5-Audio,`desta` package (own venv)     | `hf`                            |
| `melt/hf/voxtral`     | Voxtral Mini 3B, transformers + mistral-common  | `hf`                            |
| `melt/hf/azeros`      | AZeroS, Auden's `AzerosModel` (own venv)        | `hf`                            |
| `smurf/<checkpoint>`  | a SMURF (NeMo) checkpoint, SALM's`generate()` | `smurf`                         |
| `melt/vllm/<model>`   | reserved, not implemented                       | —                                |

`melt/hf/<model>` loads a Hub revision pinned in the code (the table in [baseline-providers.md](baseline-providers.md)); there is no path to pass.
The prompt path follows from the name, and the launcher sets it.

## 2. Models x benchmarks config

One YAML per campaign, e.g. [configs/eval/speechval-canary.yaml](../configs/eval/speechval-canary.yaml):

```yaml
name: my-campaign
output_dir: ${EVAL_ROOT}/my-campaign      # where everything goes

models:
  - name: qwen2-audio                      # folder name and row in the report
    model: melt/hf/qwen2_audio
    args: [-M, batch_size=8]               # extra `inspect eval` arguments
    skip: [mcif-long-*]                    # dataset_ids not to run
    instruction:                           # for benchmarks with `needs_instruction`
      asr: "Transcribe this audio."
  - name: my-melt-run
    model: melt/checkpoints/melt/MA-v1.2.7 # relative = from the repo root
    venv: ${MELT_VENV_PATH}                # optional: a venv other than the default

benchmarks:
  - name: librispeech
    spec: configs/hf/librispeech-hf-test-clean.yaml   # or  frozen_set: <dir>
    needs_instruction: true                # its samples carry no prompt of their own
    slices:                                # one job per slice
      - {task: asr, dataset_id: librispeech-test-clean, time: "02:00:00"}
  - name: air-bench
    spec: configs/hf/air-bench.yaml
    judge: melt/hf/qwen3_omni              # grades the audio_chat slices
    slices:
      - {task: audio_mcq, dataset_id: air-bench-foundation-speech}
      - {task: audio_chat, dataset_id: air-bench-chat-speech}
```

- A **slice** is one `(task, dataset_id)` of a benchmark. A **job** is one
  model on one slice: one `inspect eval`, one log. On a site that packs slices
  (see "Packs" below), several jobs share one SLURM job; each still has its own log.
- `instruction` is only used for `hf` and `smurf` models. MELT reads its prompt
  from the checkpoint's `training_config.yaml`, and a provider that ignores the
  prompt (Whisper) gets none even when a benchmark marks `needs_instruction`.
- `args_by_task` (optional, a model entry): extra `inspect eval` arguments for
  slices of one task, on top of `args`. Whisper uses it to run one entry in both
  modes (`args: [-M, batch_size=8]`, `args_by_task: {st: [-M, task=translate]}`).
- `args_by_benchmark` (optional, a model entry): the same, keyed by benchmark name. Qwen3-ASR
  and Cohere use it for a looser `--fail-on-error` on pooled FLEURS ASR, where the samples in
  languages they lack fail one by one; every other slice keeps the default 5 %.
- `instruction_override` (optional, a model entry): `true`, or a list of tasks. The entry's
  instruction replaces the prompt a corpus ships (MCIF, AIR-Bench) for those tasks: a model
  whose input is a control code (Canary, Cohere, Qwen3-ASR, Whisper-lang) needs it everywhere,
  Voxtral only for `[asr, chunked_asr]`. A listed task with no instruction is skipped.
- `system` (optional, a model entry): a system prompt per task, with `default`
  for any task not listed. Passed to the slice's job as `-M system_prompt=...`.
- `model_config_override` (optional, a model entry, `smurf` models): a YAML
  merged onto the checkpoint's stored model config, relative to the repo root.
  Passed as an absolute `-M model_config_override=...`. See
  [smurf-provider.md](smurf-provider.md) for the `eurollm` format.
- `mcq_instruction` (optional, a model entry, `hf` models): replaces the
  instruction of `audio_mcq` samples with a template using `{question}` and
  `{options}` (`"a", "b" or "c"`). Passed as `-T mcq_instruction=...`. Only
  DeSTA2.5 sets it, to follow its authors' layout.
- A slice may add `args` (e.g. `[--max-tokens, "4096"]`) and `time` (the SLURM
  wall clock; in a pack, the pack's minimum wall clock and the order slices are taken in, longest first).
- `benchmarks` may instead be the path of a suite file holding the list
  (`benchmarks: configs/eval/suites/speechval-dev.yaml`). The real configs do this, so
  every campaign scores the same benchmark definitions; a campaign that runs
  part of a suite says so with `skip`, never with its own copy of the list.
- `skip` (a model entry, or the whole config): globs matched against a
  benchmark's name and each slice's `dataset_id`. A model's skip is what that
  model cannot run; the config's is what the campaign leaves out.
- `skip_post_scorers` (the whole config): post-hoc scorers not to run where
  this config is used (e.g. a metric whose model is not in the metrics venv on
  that site). They are not declared in the logs either, so the report does not
  show them as pending.
- The output folder's `config.yaml` is the config with its suite expanded.

## 3. The commands

```bash
python scripts/evaluate.py plan     CONFIG --site bocconi   # what would run, what is done, what is skipped and why
python scripts/evaluate.py run      CONFIG --site bocconi   # start every job without a successful log
python scripts/evaluate.py status   CONFIG --site bocconi   # done / queued / failed / missing
python scripts/evaluate.py score    CONFIG --site bocconi   # grade audio_chat slices with the benchmark's judge
python scripts/evaluate.py report   CONFIG --site bocconi   # CSV + Excel
python scripts/evaluate.py prefetch CONFIG --site bocconi   # download datasets + baseline weights (login node)
```

The usual loop:

1. `prefetch` once. Compute nodes may have no internet.
2. `plan`, then read it.
3. `run --wait`: submits, waits for the queue to empty, writes the report.
4. `status`. If something failed, fix it and `run` again: only what has no
   successful log is started again.
5. `score --wait`, if a benchmark has a judge.

Useful options: `--models a b`, `--benchmarks x`, `--out DIR` (instead of
`output_dir`), and `run --limit 5` for a smoke test (5 samples per job, written
to `<output_dir>/smoke-limit5/` so it never counts as the real run).

### The paper table

`report` (and `run --wait`, which calls it) also writes
`<output_dir>/results/table.tex`: one `longtable`, grouped by task, benchmark
and language, with one column per model and the best value per row in bold.
Cells a model cannot cover (a `languages` or `skip` rule in the config) are
`n/a`; slices with no successful log yet are `--`.

A baseline can stay in the campaign and still be left out of that table -- for
example one that ran in a first pass and was then stopped -- by listing it under
a top-level `table_exclude:` in the config. Its logs, and its rows in
`results/summary.csv` / `results.xlsx`, are untouched.

### Scheduling one checkpoint's whole battery

`scripts/fondue_checkpoint.sh <step>` does the four commands above for a single
Fondue checkpoint, in the one order that fits `gpu-short`'s 4 h job cap: it adds
`fondue-step-<step>` to the campaign config (textually, reusing the
`&fondue_args` anchor, so it is idempotent and keeps the comments), runs the
eval as three sub-4 h packs — ASR, FLEURS ST, the rest of ST — repeating any
phase that timed out, and then scores the ST logs with MetricX. `--dry-run`
prints the plan and changes nothing; `--no-score` stops after the eval;
`--config-only` just adds the model entry.

```bash
nohup scripts/fondue_checkpoint.sh 33000 > /tmp/fondue-33000.log 2>&1 &
```

It runs for several hours, so start it detached. It drives the launcher over
ssh when the local host has no SLURM client, and in place when it does; the
campaign config it edits defaults to
`$EVAL_ROOT/speechval-fondue/config.yaml` (`MELT_FONDUE_CONFIG` overrides).

The two Fondue anneal families (synth and no-synth) went out as whole
campaigns through `scripts/fondue_anneal_battery.sh`: four lanes — each
family split into its equal-step pairs (scheduled first) and its tail steps —
each lane one checkpoint at a time through the scheduler above, all four
concurrent. Every checkpoint launch is gated on a `.verified` marker
(the mn5 → nyx copy writes one per folder) and on a live ssh ControlMaster
socket, and the battery pre-adds every model entry before any lane starts so
concurrent lanes never race on the campaign config. `--dry-run` prints the
lanes and gate results; re-running only resumes what has no successful log.

### Where it runs

- `--site <name>`: through SLURM, using `infra/sites/<name>.sh` for the venv,
  partition and paths. That file is the only per-machine piece: to add a
  machine, copy `infra/sites/example.sh`.
- `--local`: one job after another on this machine, in the current venv. Use
  it on a machine where the GPU is yours or inside an `srun` allocation, never
  on a shared GPU outside SLURM (see AGENTS.md).

### Packs: whole-node sites (JUPITER)

Some sites only allocate whole nodes, so a 1-GPU job per slice would leave the
other GPUs idle and reload the model for every slice. When the site file
exports `MELT_PACK_GPUS` (JUPITER: 4), `run` submits the pending slices as
**packs** instead:

- one pack = one SLURM job on one node = one model with one set of model
  arguments (`-M ...`, `--max-tokens`, ...) and many slices;
- inside it, one worker per GPU (`melteval/pack.py`): it loads the model once
  and takes the next unclaimed slice until none are left;
- every slice still writes its own log into its own folder, so `status`,
  `report`, `score` and the watcher work as before. A slice that failed, or
  that the pack ran out of time for, is `failed`/`missing` and the next `run`
  retries it, in a new pack.

On a site where one GPU per job is the norm, packing still pays when the queue
is capped: a slot then holds many slices instead of one. `MELT_PACK_GPUS=1`
turns it on for a single run, and `MELT_PACK_TIME` / `MELT_PACK_MAX_SLICES`
size the packs to the slices at hand (Bocconi: 12 Europarl slices per pack,
10 h ceiling), so the long-slice run can stay unpacked.

The command does not change:

```bash
python scripts/evaluate.py plan configs/eval/speechval-fondue-anneal-synth-test.yaml --site artemis      # ends with the packs `run` would submit
python scripts/evaluate.py run  configs/eval/speechval-fondue-anneal-synth-test.yaml --site artemis --limit 5 --wait   # smoke test: a few packs, not one job per slice
```

A config tunes packs with a `pack:` block (read only where packs are on):

```yaml
pack:
  time: "06:00:00"   # wall clock of each pack; never less than its longest slice's `time:`
  max_slices: 20     # more slices than this go round-robin into several packs (in parallel, on several nodes)
  # gpus: 4          # overrides the site's MELT_PACK_GPUS
```

`pack: false` in a config, or `MELT_PACK_GPUS=0` in the shell, goes back to one
job per slice. A pack queued or running shows up in `squeue -o %k` as
`melteval-pack:<output_dir>/packs/<id>.json`, the manifest listing its slices;
the job's own output is `<output_dir>/packs/<id>-slurm-<jobid>.out` (which slice
each GPU is on) and each slice's inspect output is
`<log_dir>/pack-<jobid>-gpu<N>.out`.

### What calls what

```
scripts/evaluate.py run
  └─ per job:  infra/runners/submit_eval.sh <site> <model> <eval_set> <args>   (SLURM)
               or bash infra/run_eval.sbatch  <model> <eval_set> <args>         (--local)
                 └─ inspect eval melteval/tasks.py@speech --model <model> -T prompt_style=<family> ...
  └─ per pack (site with MELT_PACK_GPUS): infra/runners/submit_pack.sh <site> <output_dir>/packs/<id>.json
                 └─ infra/run_eval_pack.sbatch: one `python -m melteval.pack <manifest>` per GPU
                      └─ per slice, in the same process: the same `inspect eval ...` as above
                      └─ melteval/providers/router.py → MELTAPI | Qwen2AudioAPI | Qwen3OmniAPI | WhisperAPI | Desta25API
                         (smurf/... → SmurfAPI)
```

`run_eval.sbatch` also works on its own, for a single job:
`infra/runners/submit_eval.sh bocconi melt/hf/qwen2_audio configs/hf/librispeech-hf-test-clean.yaml -T task_filter=asr -T instruction='"Transcribe this audio."'`.

## 4. The judge

`score` grades the `audio_chat` slices of a benchmark with `judge:`, which is any model name:

```yaml
judge: melt/hf/qwen3_omni        # local: loaded text-only; a GPU job (SLURM, or here with --local)
judge: openai/gpt-4o             # a paid API: needs OPENAI_API_KEY; run here, no GPU
judge_args: {temperature: 0}     # optional model arguments for the judge
judge_venv: ${JUDGE_VENV}        # optional venv (e.g. one with the provider's SDK)
```

A log already graded by the judge's scorer is skipped (`--rescore` to redo).
The scores are written into the same log, so `report` picks them up.

The same command runs the benchmark's post-hoc **metric** scorers when a slice
declares `post_scorers:` and its benchmark `post_venv:` — MCIF's official
WER/COMET/BERTScore, and COMET for FLEURS. Those load a model of their own and
pin their own `transformers`, hence a venv apart, pointed at by
`$METRICS_VENV_PATH` (each site file sets a default). Build it with
`infra/setup/metrics_venv.sh`, which installs `mcif-bench` 2.0 from git (its
`mweralign` resegmentation needs no external binary), then warm the offline
cache for the metric checkpoints and MCIF references — see
[../README.md](../README.md#reproducing-mcifs-official-metrics-wercometbertscore).

## 5. The output folder

The config's `output_dir`, usually `${EVAL_ROOT}/<campaign>`.

To put it somewhere else:

- one command: `--out /another/path`;
- one campaign: change `output_dir:` in its YAML;
- every campaign on a machine: `export EVAL_ROOT=/another/path` in the shell,
  or change the default in `infra/sites/<site>.sh`.

```
<output_dir>/
  config.yaml                              copy of the config used
  submissions.jsonl                        one line per job started: when, how, SLURM job id
  logs/<model>/<benchmark>/<slice>/
      <timestamp>_speech-....json          the inspect log: every sample, prompt, answer, score
      slurm-<jobid>.out                    the job's stdout (local runs: local-<time>.out)
  results/
      summary.csv                          headline metric per (benchmark, slice) x model
      results_long.csv                     every metric, one row each
      results.xlsx                         summary, one sheet per benchmark, and `runs`
```

- A job is done when its folder holds a log with `status: success`. That is
  all `run` and `status` look at, so deleting a log re-runs the job.
- `inspect view --log-dir <output_dir>/logs` browses the logs sample by sample.
- The `runs` sheet names the log each number came from. When a slice has
  several successful logs, the newest wins.
