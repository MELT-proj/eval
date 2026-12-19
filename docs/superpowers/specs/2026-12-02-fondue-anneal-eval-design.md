# Fondue anneal checkpoints on speechval-dev (ASR + ST) — design

Written 2026-12-02, before any scheduling. Source material: the checkpoint
recap (`/mnt/scratch-nyx/giuseppe/ANNEAL-CHECKPOINTS-NOTE.md`), the
speechval handoff memo, `docs/speechval.md`,
`docs/running-evaluations.md`, and the existing campaign
`/mnt/scratch-artemis/giuseppe/melt-data/eval-runs/speechval-fondue/`.

## Intent

Evaluate the 17 checkpoints kept from the two Fondue annealing runs on the
speechval-dev suite (ASR + ST, 148 slices per model after the 22 skips), with
the same recipe the seven constant-phase checkpoints already ran, so the
numbers join that series. The two questions the checkpoints were kept for:

1. does the anneal recover zero-shot En→X and low-resource ST that declined
   after 17k (a per-family curve over steps), and
2. does SpeechBlocks-Synth help or hurt (synth vs no-synth at equal step).

## Constraints

- Two families share step numbers (56000, 57000, 61000, 63000, 64000 exist in
  both) and step N of one is a different model from step N of the other. They
  must never be pooled: separate campaigns, family-unique model names.
- Only checkpoints with a `.verified` marker are evaluated; the mn5→nyx copy
  was still running at planning time (no-synth 63000/64000 pending, ~30 min
  each). The scheduler refuses an unverified folder rather than guessing.
- Everything goes through SLURM on artemis, driven from nyx over ssh
  (no sbatch on nyx). Packs stay at 3 h under the gpu-short 4 h cap.
- The artemis launcher is a snapshot without the wrapper, so the wrapper runs
  from the nyx checkout; only `scripts/evaluate.py` runs on artemis, and it
  is the version the seven finished checkpoints already used.
- Checkpoints (~9.1 GB each) stay where they are on nyx scratch, which
  artemis mounts; nothing is copied. Logs add ~2.2 GB per model (~37 GB
  total) on 1.5 TB free.

## Approaches

1. **One campaign, both families.** Rejected: the shared step numbers collide
   on model names (`fondue-step-61000` cannot be two models), and a single
   logs tree invites exactly the pooling the checkpoint note forbids.
2. **Two campaigns, one per family** (chosen): `speechval-fondue-anneal-synth`
   and `speechval-fondue-anneal-nosynth`, each with its own config and output
   dir; model names carry the family (`fondue-anneal-synth-step-61000`), so
   no later analysis keyed on model names can mix them, and pairing at equal
   step across campaigns is trivial.
3. **Drive `scripts/evaluate.py` directly, drop the wrapper.** Rejected: the
   wrapper already encodes the proven sequence (three ≤3 h packs in
   gpu-short's 4 h, retry rounds, MetricX post-scoring, per-model status);
   it just needs two env-gated additions to be reusable here.

## The how

- Campaign configs, built by copying the *expanded*
  `eval-runs/speechval-fondue/config.yaml` (suite in place, the 22-slice skip
  list, all 72 Europarl directions) and replacing the model block with one
  seed entry per family; hand-written twin configs committed in the repo as
  `configs/eval/speechval-fondue-anneal-{synth,nosynth}.yaml`. The wrapper's
  config editor then clones the seed for every further checkpoint.
- Wrapper (`scripts/fondue_checkpoint.sh`), two env-gated, default-preserving
  additions: `MELT_MODEL_PREFIX` (model name `<prefix>-step-<N>`, default
  `fondue`) and `MELT_SSH_SOCKET` (adds `-S <socket>` to its ssh calls, so a
  ControlMaster the user opens once is reused without a config edit).
  Tests in `tests/test_fondue_checkpoint.py` extended accordingly.
- Driver (`scripts/fondue_anneal_battery.sh`): per family, steps ordered
  pairs first (56000, 57000, 61000, 63000, 64000), then the tails (synth
  62000, 65000, 66000, 67000; no-synth 58000, 59000, 60000); gates on the
  `.verified` marker and socket liveness before each checkpoint, then calls
  the wrapper once per checkpoint (eval rounds + MetricX, as before) and
  checks the run ended `148 done`. Each family runs two lanes (pairs, then
  tails) concurrently — at most four packs in flight, per the user's choice.
  The scheduler edits `campaign.yaml`, a file distinct from the
  `config.yaml` snapshot evaluate.py rewrites inside the output folder.
- Pre-flight once the socket is open: `squeue`/`df` on artemis, `evaluate.py
  plan` for both campaigns, and a look at the first pack's first log of the
  first checkpoint before letting the battery run unattended.

## Success

Per checkpoint: 148 successful logs, inline WER/BLEU/chrF, MetricX on every
ST slice, and the two families visible in the worklog as separate series.
