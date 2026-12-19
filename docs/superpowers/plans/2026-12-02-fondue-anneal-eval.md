# Fondue Anneal speechval-dev Battery — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Evaluate all 17 Fondue anneal checkpoints (two families) on the speechval-dev ASR+ST suite via the existing `fondue_checkpoint.sh` → artemis-SLURM path, in two family-separate campaigns, pairs first, four batteries in flight.

**Architecture:** Extend `scripts/fondue_checkpoint.sh` with three env-gated/default-preserving behaviors (model-name prefix, ssh ControlMaster socket, nonzero exit when slices remain), build two campaign configs (repo twins + expanded copies the wrapper edits), and add a driver that runs four lanes — per family, one lane of paired steps, one of tails — gating on `.verified` markers and socket liveness.

**Tech Stack:** bash (wrapper, driver), pytest via `tests/test_fondue_checkpoint.py`'s existing ssh-stub harness, YAML campaign configs consumed by `scripts/evaluate.py` (runs on the artemis snapshot).

**Spec:** `docs/superpowers/specs/2026-12-02-fondue-anneal-eval-design.md`

## Global Constraints

- GPU work only through SLURM on artemis, driven from nyx over ssh; never on a login node. Pack wall time stays `03:00:00` (gpu-short caps at 4 h).
- Only checkpoints with a `.verified` marker are evaluated; an unverified folder is a hard stop for that lane, never a silent skip.
- The two families never share a model name: prefixes `fondue-anneal-synth` / `fondue-anneal-nosynth`.
- Campaigns: `speechval-fondue-anneal-synth` (9 ckpts from `/mnt/scratch-nyx/giuseppe/fondue-anneal-keep`), `speechval-fondue-anneal-nosynth` (8 from `/mnt/scratch-nyx/giuseppe/anneal-nosynth-keep`). Configs the wrapper edits: `/mnt/scratch-artemis/giuseppe/melt-data/eval-runs/<campaign>/config.yaml`.
- Checkpoint steps — synth: 56000 57000 61000 62000 63000 64000 65000 66000 67000; no-synth: 56000 57000 58000 59000 60000 61000 63000 64000. Pairs (both families): 56000 57000 61000 63000 64000.
- ssh socket: `~/.ssh/cm/artemis.sock` (ControlMaster the user opens once; never prompts from scripts).
- The artemis launcher snapshot (`/mnt/scratch-artemis/giuseppe/melt-eval-speechval`) is used as-is; the wrapper and driver run from this nyx checkout. Do not sync anything to the snapshot.
- Do not commit the pre-existing uncommitted edit to `configs/eval/speechval-fondue.yaml`; stage only files this plan creates/modifies.
- Repo conventions: ruff (line length 119), no `typing` imports, tests go into existing files where one fits.
- Each finished model = **148 successful logs** (170 slices − 22 skips).

## Review Focus

- **Model-name collision across families** (same step number in both) silently pooling the two families in any name-keyed analysis — pinned by Task 1's tests: the prefixed name is written to the config *and* used in every `--models` call.
- **ssh without the socket** prompting for a passphrase and hanging an unattended battery — pinned by Task 2: every ssh invocation carries `-S <socket>` when `MELT_SSH_SOCKET` is set.
- **Incomplete battery reported as success** (exit 0 with slices still missing after all rounds) — pinned by Task 3: exit 1, no MetricX score call, status still printed.
- **Corrupted YAML after a config edit** in the dumper-anchor style of the expanded campaign snapshot — pinned by Task 4's `yaml.safe_load` validation of both new expanded configs, plus the existing generated-style tests.
- **An unverified checkpoint reaching SLURM** while the mn5→nyx copy is still running or has failed — pinned by Task 5: the driver refuses the checkpoint before invoking the wrapper.

---

### Task 1: Wrapper — `MELT_MODEL_PREFIX`

**Files:**
- Modify: `scripts/fondue_checkpoint.sh` (env block near line 26, `MODEL=` near line 74, header comment lines 21–27)
- Test: `tests/test_fondue_checkpoint.py`

**Interfaces:**
- Produces: env var `MELT_MODEL_PREFIX` (default `fondue`) → model name `<prefix>-step-<N>`, used consistently in `--models` filters and the config entry name. Later tasks (driver) set it per family.

- [ ] **Step 1: Write the failing tests**

In `tests/test_fondue_checkpoint.py`, extend `run_script` with a optional `env` merge (or pass `MELT_MODEL_PREFIX` through `scheduling_run`), then:

```python
def test_model_prefix_renames_the_entry(campaign):
    run_script(campaign, "33000", "--config-only", env={"MELT_MODEL_PREFIX": "anneal-synth"})
    text = campaign["config"].read_text()
    assert "- name: anneal-synth-step-33000" in text
    assert "- name: fondue-step-33000" not in text
    assert "checkpoint-33000" in text

def test_model_prefix_defaults_to_fondue(campaign):
    run_script(campaign, "33000", "--config-only")
    assert "- name: fondue-step-33000" in campaign["config"].read_text()
```

And one scheduling-path test asserting the stub ssh log contains `--models anneal-synth-step-33000` when the prefix is set.

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_fondue_checkpoint.py -k prefix -v`
Expected: FAIL (entries named `fondue-step-33000`).

- [ ] **Step 3: Implement in `scripts/fondue_checkpoint.sh`**

Add `PREFIX="${MELT_MODEL_PREFIX:-fondue}"` to the env block, change `MODEL="fondue-step-${STEP}"` to `MODEL="${PREFIX}-step-${STEP}"`, and document `MELT_MODEL_PREFIX` in the header comment block (lines 21–27, printed by `usage`).

- [ ] **Step 4: Run the full test file**

Run: `pytest tests/test_fondue_checkpoint.py -v`
Expected: PASS (existing tests assert `fondue-step-`, which stays the default).

- [ ] **Step 5: Commit**

```bash
git add scripts/fondue_checkpoint.sh tests/test_fondue_checkpoint.py
git commit -m "fondue scheduler: MELT_MODEL_PREFIX so two families never share a model name"
```

### Task 2: Wrapper — `MELT_SSH_SOCKET`

**Files:**
- Modify: `scripts/fondue_checkpoint.sh` (env block, `launch()` ssh line ~207, header comment)
- Test: `tests/test_fondue_checkpoint.py`

**Interfaces:**
- Consumes: ControlMaster socket opened by the user (`ssh -M -S ~/.ssh/cm/artemis.sock -fN artemis`).
- Produces: env var `MELT_SSH_SOCKET`; when set, every wrapper ssh call runs `ssh -S "$MELT_SSH_SOCKET" "$SITE" …`; unset → unchanged behavior.

- [ ] **Step 1: Write the failing test**

```python
def test_ssh_calls_go_through_the_control_socket(sched):
    result, calls = scheduling_run(sched, [""], env={"MELT_SSH_SOCKET": "/tmp/cm.sock"})
    assert result.returncode == 0, result.stderr
    assert calls and all(call.startswith("-S /tmp/cm.sock") for call in calls), calls
```

(The ssh stub logs `$*` before shifting the host, so `-S` appears at the start of each logged call. Extend `scheduling_run` to merge extra env.)

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_fondue_checkpoint.py -k socket -v` → FAIL (no `-S` in calls).

- [ ] **Step 3: Implement**

In `launch()`'s ssh branch, build the option array once near the top (`SSH_OPTS=(); [[ -n "${MELT_SSH_SOCKET:-}" ]] && SSH_OPTS+=(-S "$MELT_SSH_SOCKET")` — quotes inside a `${:+}` expansion are literal, so an array is the safe form under `set -u`) and call `ssh "${SSH_OPTS[@]}" "$SITE" …`; document `MELT_SSH_SOCKET` in the header comment.

- [ ] **Step 4: Run the full test file** → PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fondue_checkpoint.sh tests/test_fondue_checkpoint.py
git commit -m "fondue scheduler: reuse a ControlMaster socket instead of prompting for a key"
```

### Task 3: Wrapper — nonzero exit (and no scoring) when slices remain

**Files:**
- Modify: `scripts/fondue_checkpoint.sh` (tail: rounds loop → scoring, lines ~223–246)
- Test: `tests/test_fondue_checkpoint.py`

**Interfaces:**
- Produces: exit 1 when `needs_work` still reports missing/failed slices after `MELT_ROUNDS`, with the per-model status printed first and **no** MetricX score call made. Exit 0 unchanged when every slice has a successful log. The driver (Task 5) relies on this exit code.

- [ ] **Step 1: Write the failing test**

```python
def test_incomplete_battery_fails_instead_of_scoring(sched):
    result, calls = scheduling_run(sched, ["missing  fondue-step-33000 x a/b"], rounds="1")
    assert result.returncode != 0
    assert not any("evaluate.py score" in call for call in calls)
```

- [ ] **Step 2: Run to verify it fails** → FAIL (current script exits 0 and scores).

- [ ] **Step 3: Implement**

After the rounds loop: `if needs_work; then` print `slices are still missing after N round(s); not scoring` to stderr, run the final `launch status`, `exit 1`. Only when `! needs_work` fall through to the MetricX score step and the final status. Leave the existing in-loop retry logic untouched.

- [ ] **Step 4: Run the full test file** → PASS (`test_every_launcher_call_carries_the_site`, `test_a_round_with_missing_slices_is_retried`, `test_a_failing_status_call_is_not_read_as_done` all still green).

- [ ] **Step 5: Commit**

```bash
git add scripts/fondue_checkpoint.sh tests/test_fondue_checkpoint.py
git commit -m "fondue scheduler: fail loudly when slices remain instead of scoring a partial battery"
```

### Task 4: Campaign configs (repo twins + expanded copies)

**Files:**
- Create: `configs/eval/speechval-fondue-anneal-synth.yaml`
- Create: `configs/eval/speechval-fondue-anneal-nosynth.yaml`
- Create (outside the repo): `/mnt/scratch-artemis/giuseppe/melt-data/eval-runs/speechval-fondue-anneal-synth/config.yaml` and `.../speechval-fondue-anneal-nosynth/config.yaml`

**Interfaces:**
- Produces: two campaign configs with one seed model entry each — `fondue-anneal-synth-step-56000` (ckpt `/mnt/scratch-nyx/giuseppe/fondue-anneal-keep/checkpoint-56000`) and `fondue-anneal-nosynth-step-56000` (ckpt `/mnt/scratch-nyx/giuseppe/anneal-nosynth-keep/checkpoint-56000`) — with the same `venv` and `args` as the existing Fondue entries (`batch_size=8`, processor/format_config/tokenizer from `/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/`). The wrapper's config editor clones the seed for every further checkpoint.

- [ ] **Step 1: Write the repo twins**

Per family: copy `configs/eval/speechval-fondue.yaml`, keep its comment block (rewritten for the anneal), set `name:`/`output_dir:` to the campaign, replace the `models:` block with the single seed entry (`args: &fondue_args` with the four pairs), keep `benchmarks: configs/eval/suites/speechval-dev.yaml`, the 22-entry `skip:` list, and set `pack: time: "03:00:00"`, `max_slices: 200`, `gpus: 1`.

- [ ] **Step 2: Write the expanded copies on artemis scratch**

From nyx (the mount is read-write): copy the existing expanded `/mnt/scratch-artemis/giuseppe/melt-data/eval-runs/speechval-fondue/config.yaml`, then with a small python edit swap `name:`, `output_dir:`, and the whole `models:` block (seed entry in that file's style: column-0 `- name:`, `args: &id001` with the inline list) in one pass per campaign. Do not touch anything else (suite, skip list, pack block stay).

- [ ] **Step 3: Validate**

```bash
python3 -c "import yaml,sys; [yaml.safe_load(open(p)) for p in sys.argv[1:]]" \
  /mnt/scratch-artemis/giuseppe/melt-data/eval-runs/speechval-fondue-anneal-{synth,nosynth}/config.yaml
```

Expected: no exception; each doc has exactly 1 model, `benchmarks` list of 8, `pack.time == "03:00:00"`, and the 22-entry `skip`.

- [ ] **Step 4: Dry-run the wrapper against both**

```bash
MELT_FONDUE_CONFIG=<synth config> MELT_FONDUE_CKPT_ROOT=/mnt/scratch-nyx/giuseppe/fondue-anneal-keep \
MELT_MODEL_PREFIX=fondue-anneal-synth scripts/fondue_checkpoint.sh 57000 --dry-run
```

Expected: prints "model entry would be added: `fondue-anneal-synth-step-57000`" with the seed's args, and the three phases.

- [ ] **Step 5: Commit the repo twins (and the design doc)**

```bash
git add configs/eval/speechval-fondue-anneal-synth.yaml configs/eval/speechval-fondue-anneal-nosynth.yaml \
  docs/superpowers/specs/2026-12-02-fondue-anneal-eval-design.md
git commit -m "configs: speechval campaigns for the two Fondue anneal families"
```

### Task 5: Driver — `scripts/fondue_anneal_battery.sh`

**Files:**
- Create: `scripts/fondue_anneal_battery.sh`
- Modify: `docs/running-evaluations.md` (one short paragraph in "Scheduling one checkpoint's whole battery" pointing to the driver and the two new campaigns)

**Interfaces:**
- Consumes: Task 1–3 wrapper (env `MELT_FONDUE_CONFIG`, `MELT_FONDUE_CKPT_ROOT`, `MELT_MODEL_PREFIX`, `MELT_SSH_SOCKET`, exit codes), Task 4 configs.
- Produces: `scripts/fondue_anneal_battery.sh [--dry-run]` — four lanes: (synth pairs `56000 57000 61000 63000 64000`), (synth tails `62000 65000 66000 67000`), (no-synth pairs `56000 57000 61000 63000 64000`), (no-synth tails `58000 59000 60000`); each lane sequential, all four concurrent; per log file under `/mnt/scratch-nyx/giuseppe/fondue-anneal-eval/`; re-runnable (the wrapper only submits slices without a successful log).

- [ ] **Step 1: Implement the driver**

Structure: a `lane()` function taking family prefix, ckpt root, config path and a step list; per step, in order: (a) gate `$CKPT_ROOT/checkpoint-<N>/.verified` exists — else print `checkpoint-<N> has no .verified marker; copy from mn5 still running or failed — stopping this lane` and stop the lane; (b) gate the socket with `ssh -S "$MELT_SSH_SOCKET" -O check artemis` — else stop the lane with the reopen command; (c) run `scripts/fondue_checkpoint.sh <N>` with the env set; a nonzero wrapper exit logs `checkpoint-<N> did not finish cleanly` and the lane moves on (later checkpoints are independent), remembering the failure. Lanes run as background subshells; the driver waits, prints a summary, and exits nonzero if any lane stopped on a gate or any checkpoint failed. `--dry-run` prints the lanes and gates without invoking anything.

- [ ] **Step 2: Verify with `--dry-run`**

Run: `scripts/fondue_anneal_battery.sh --dry-run`
Expected: the four lanes with their step lists, per-step checkpoint paths, gate results (`.verified` present/absent per the current copy state), config paths — and no other output.

- [ ] **Step 3: Shellcheck the script**

Run: `shellcheck scripts/fondue_anneal_battery.sh scripts/fondue_checkpoint.sh` (if unavailable: `bash -n` both).
Expected: no new warnings beyond the wrapper's existing `SC2086` suppression comment.

- [ ] **Step 4: Run the full pytest suite**

Run: `pytest tests -q`
Expected: PASS (unit set; integration tests skip without `MELTEVAL_SHAR_ROOT`).

- [ ] **Step 5: Commit**

```bash
git add scripts/fondue_anneal_battery.sh docs/running-evaluations.md
git commit -m "scripts: four-lane driver for the Fondue anneal speechval battery"
```

### Task 6: Pre-flight on artemis (needs the open socket)

**Files:** none (verification only).

- [ ] **Step 1: Confirm the socket and the cluster state**

```bash
ssh -S ~/.ssh/cm/artemis.sock -O check artemis
ssh -S ~/.ssh/cm/artemis.sock artemis 'squeue -p a6000 -h | wc -l; df -h /mnt/scratch-artemis | tail -1'
```

Expected: `Master running`; a queue snapshot; ≥1 TB free.

- [ ] **Step 2: Confirm the mn5 copy finished**

`tail -1 /mnt/scratch-nyx/giuseppe/anneal-pull.log` → `ALL DONE`, and 17 `.verified` markers across both roots (if not: only lanes whose steps are verified may start; the driver gates this itself, but say so to the user).

- [ ] **Step 3: Plan both campaigns on artemis**

```bash
ssh -S ~/.ssh/cm/artemis.sock artemis \
  'cd /mnt/scratch-artemis/giuseppe/melt-eval-speechval && /mnt/scratch-artemis/giuseppe/venvs/melteval/bin/python scripts/evaluate.py plan <expanded config> --site artemis'
```

Expected per campaign: one model, 148 slices to run (16 ASR + 132 ST), 22 skipped, no unset environment variable, and the three packs listed.

### Task 7: Launch and first-pack sanity

**Files:** none (operational).

- [ ] **Step 1: Start the battery detached**

```bash
mkdir -p /mnt/scratch-nyx/giuseppe/fondue-anneal-eval
nohup scripts/fondue_anneal_battery.sh > /mnt/scratch-nyx/giuseppe/fondue-anneal-eval/battery.log 2>&1 &
```

- [ ] **Step 2: Sanity-check the first finished slice**

After the first ASR pack completes (~1 h + queue), read one LibriSpeech log of `fondue-anneal-synth-step-56000` (newest `logs/fondue-anneal-synth-step-56000/librispeech-validation-clean/*/…​.json`): completions are real transcripts, WER is in the same ballpark as `fondue-step-55167` (single-digit), no empty/garbage generations. If it looks wrong: stop the battery (`pkill -f fondue_anneal_battery`), investigate before burning GPU-hours — this is the cheap moment to catch a prompt/format mismatch.

- [ ] **Step 3: Hand off to unattended running**

Leave the battery running; it retries failed phases and reports per-checkpoint completion. Monitor via the driver logs and `squeue`/status; every lane must end with all its checkpoints at `148 done`. Report the summary to the user and offer a scheduled daily check-in.
