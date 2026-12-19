# Bocconi HPC cluster (short_gpuh200 / short_gpunew / short_gpua100, etc).
# See _my_docs/crosscheck_bocconi.md for the sinfo/sacctmgr breakdown this is
# based on.
#
# Compute nodes have outbound internet (unlike mn5), so HF_HUB_OFFLINE is not
# forced -- override it yourself once a cache is warm and you want to pin to
# it.

# --- python environment -------------------------------------------------
# The smurf-eval venv built per docs/replication_notes.md (fbk_speechllm +
# NeMo pinned <3.0.0 + peft/fiddle + melt-eval[hf,metrics]). Lives inside the
# repo on this cluster, not under $HOME/venvs.
export VENV_PATH="${VENV_PATH:-$HOME/repos/eval/.venv/bin/activate}"

# MELT checkpoints need melt-proj (from a sibling ../training checkout), whose
# `shar` extra pins lhotse/torch differently from the NeMo stack above, so MELT
# gets its own venv here. configs/eval/*.yaml points MELT models at it; for a
# one-off run, override VENV_PATH with it.
#   uv venv --python 3.12 $HOME/repos/eval/.venv-melt
#   VIRTUAL_ENV=$HOME/repos/eval/.venv-melt uv pip install --prerelease=allow -e ".[shar,hf,metrics]"
export MELT_VENV_PATH="${MELT_VENV_PATH:-$HOME/repos/eval/.venv-melt/bin/activate}"
# DeSTA2.5-Audio needs the `desta` package in its own venv (docs/baseline-providers.md).
export DESTA_VENV_PATH="${DESTA_VENV_PATH:-$HOME/repos/eval/.venv-desta/bin/activate}"

# Apertus-1.5 needs Swiss AI's fork of transformers, so it gets its own venv too
# (docs/baseline-providers.md).
export APERTUS_VENV_PATH="${APERTUS_VENV_PATH:-$HOME/repos/eval/.venv-apertus/bin/activate}"

# Cohere Transcribe needs transformers>=5.4, while the SMURF venv above is
# pinned to 4.57 by NeMo. It shares the MELT venv, which already carries the
# HF extras at transformers 5.23; override this to give it a dedicated venv.
# The Hub repo is gated, so its checkpoint still has to be prefetched with
# HF_TOKEN set on the login node (docs/baseline-providers.md).
export COHERE_VENV_PATH="${COHERE_VENV_PATH:-$HOME/repos/eval/.venv-melt/bin/activate}"

# Gemma 4 is loaded through transformers' AutoModelForMultimodalLM (>=5.16)
# and its processor imports torchvision. The SMURF venv (transformers 4.57)
# cannot load it, so it shares the transformers-5.23 venv above.
export GEMMA_VENV_PATH="${GEMMA_VENV_PATH:-$HOME/repos/eval/.venv-melt/bin/activate}"

# Voxtral Mini's processor tokenizes through mistral-common, which no other venv
# carries. It runs on the transformers-5.23 MELT venv once
# `uv pip install "mistral-common[audio]>=1.8.1"` is added; override for a dedicated venv.
export VOXTRAL_VENV_PATH="${VOXTRAL_VENV_PATH:-$HOME/repos/eval/.venv-melt/bin/activate}"

# AZeroS comes from Auden's own package (numpy<2, its own torch pin), so it gets its own
# venv (docs/baseline-providers.md), plus a checkout of Auden's examples/azeros.
export AZEROS_VENV_PATH="${AZEROS_VENV_PATH:-$HOME/repos/eval/.venv-azeros/bin/activate}"
export AUDEN_AZEROS_DIR="${AUDEN_AZEROS_DIR:-$HOME/repos/Auden/examples/azeros}"

# Phi-4-multimodal's remote code needs the model card's pre-5 stack
# (transformers==4.48.2, peft==0.14): under 4.57 its Phi4MMModel no longer
# exposes prepare_inputs_for_generation and peft's vision adapter fails to load.
# Built on scratch with the card's torch/torchvision pins.
export PHI4_VENV_PATH="${PHI4_VENV_PATH:-/scratch/${USER}/venvs/phi4/bin/activate}"

# Post-hoc metrics (MetricX, COMET, MCIF's official WER/BERTScore) in a venv of
# their own, built with infra/setup/metrics_venv.sh. Keep it on BeeGFS, not
# $HOME: it pins transformers<5 and pulls torch, so it must not share the model
# venv. `evaluate.py score` reads METRICS_VENV_PATH from here.
export METRICS_VENV_PATH="${METRICS_VENV_PATH:-/scratch/${USER}/venvs/metrics-eval/bin/activate}"

# --- storage (host paths) -------------------------------------------------
# The SentencePiece model spBLEU loads (sacrebleu's flores200 tokenizer). The
# `st` task checks it before generating; stage it with the recipe in README.md,
# "Staging the spBLEU model".
export SACREBLEU="${SACREBLEU:-/scratch/${USER}/sacrebleu}"

# The HF cache lives on BeeGFS (/scratch -> /mnt/beegfsnew/scratch), not under
# $HOME: /home has a 180 GB per-user quota, and one baseline's weights
# (Qwen3-Omni, ~70 GB) plus a benchmark's parquet fill most of it. Keep the
# login shell on the same cache (`export HF_HOME=...` in ~/.bashrc), or a
# download made there is not the one the job reads.
export HF_HOME="${HF_HOME:-/scratch/${USER}/hf_cache}"
# Everything a campaign writes (config.yaml, logs/, results/) goes on BeeGFS,
# not $HOME: /home has a 180 GB per-user quota and a full test campaign's
# inspect logs (one JSON per sample, CoVoST alone is 329k samples) outgrow it.
export OUTPUT_DIR="${OUTPUT_DIR:-/scratch/${USER}/eval-logs}"
# Where scripts/evaluate.py puts each campaign (configs/eval/*.yaml: output_dir).
export EVAL_ROOT="${EVAL_ROOT:-/scratch/${USER}/eval-runs}"

# --- corpora and frozen test sets (speechval-test) --------------------------
# Local Shar trees. The test frozen sets reference audio by absolute path, so
# they only work on the machine that produced them.
export AZEROS_DIR="${AZEROS_DIR:-$HOME/data/smurf/azeros}"
export AZEROS_INDEXED_DIR="${AZEROS_INDEXED_DIR:-$HOME/data/smurf/azeros-indexed}"
export LOCAL_DATASETS_DIR="${LOCAL_DATASETS_DIR:-$HOME/data/smurf/shar}"
export FROZEN_ROOT="${FROZEN_ROOT:-/scratch/${USER}/frozen/speechval-test}"
# One per local-Shar benchmark of configs/eval/suites/speechval-test.yaml.
export LIBRISPEECH_TEST_SET="${LIBRISPEECH_TEST_SET:-$FROZEN_ROOT/librispeech-test}"
export VOXPOPULI_SET="${VOXPOPULI_SET:-$FROZEN_ROOT/voxpopuli-test}"
export MLS_TEST_SET="${MLS_TEST_SET:-$FROZEN_ROOT/mls-test}"
export FLEURS24_ASR_SET="${FLEURS24_ASR_SET:-$FROZEN_ROOT/fleurs24-asr-test}"
export ITALIC_TEST_SET="${ITALIC_TEST_SET:-$FROZEN_ROOT/italic-test}"
export OUVIA_TEST_SET="${OUVIA_TEST_SET:-$FROZEN_ROOT/ouvia-test}"
export FALAR_TEST_SET=export FALAR_TEST_SET="${FALAR_TEST_SET:-$FROZEN_ROOT/falar-test}"
export FLEURS24_ST_XEN_SET="${FLEURS24_ST_XEN_SET:-$FROZEN_ROOT/fleurs24-st-xen-test}"
export FLEURS24_ST_ENX_SET="${FLEURS24_ST_ENX_SET:-$FROZEN_ROOT/fleurs24-st-enx-test}"
export COVOST2_SET="${COVOST2_SET:-$FROZEN_ROOT/covost2-test}"
export EUROPARL_ST_TEST_SET="${EUROPARL_ST_TEST_SET:-$FROZEN_ROOT/europarl-st-test}"
export TMPDIR="${TMPDIR:-$HOME/scratch/triton-eval}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TMPDIR}"

# --- scheduler -------------------------------------------------------------
# short_gpuh200: H200, 141 GB -- the checkpoint loads whole on one GPU, no
# device_map anywhere (the cleanest 1:1 with upstream). Account `calvo` has
# both `debug` and `normal` QOS, no explicit --account needed.
#
# The H200 partitions differ only in wall-clock ceiling: short_gpuh200 1h10,
# gpuh200 1 day, long_gpuh200 3 days (`scontrol show partition`). A job asking
# for more than its partition allows is rejected at submission, so unless
# MELT_PARTITION is given, pick the shortest partition that fits MELT_TIME
# (shorter partitions have more nodes and schedule sooner).
#
# QOS `normal` caps a user at 30 submitted jobs (pending + running) and 10
# running (`sacctmgr show qos`). scripts/evaluate.py reads MAX_QUEUED and
# waits for room before submitting past it, so a large matrix does not fail
# half-way at the 31st sbatch.
export MAX_QUEUED="${MAX_QUEUED:-28}"

# Default: the most short_gpuh200 allows. A time limit is only a ceiling -- a
# job that needs 6 minutes frees the GPU after 6 -- and asking for more would
# push every job onto the busier day-long partition. Slices that need longer
# say so with `time:` in the evaluation config.
_melt_time="${MELT_TIME:-01:10:00}"
_melt_seconds() {  # [D-]HH:MM:SS -> seconds
    local t="$1" d=0
    [[ "$t" == *-* ]] && { d="${t%%-*}"; t="${t#*-}"; }
    IFS=: read -r h m s <<<"$t"
    echo $(( d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#${s:-0} ))
}
if [[ -z "${MELT_PARTITION:-}" ]]; then
    if (( $(_melt_seconds "$_melt_time") <= 70 * 60 )); then
        MELT_PARTITION=short_gpuh200
    elif (( $(_melt_seconds "$_melt_time") <= 24 * 3600 + 10 * 60 )); then
        MELT_PARTITION=gpuh200
    else
        MELT_PARTITION=long_gpuh200
    fi
fi

SBATCH_ARGS=(
    --time="${_melt_time}"
    --nodes=1
    --gpus-per-node=1
    --partition="${MELT_PARTITION}"
    --qos="${MELT_QOS:-normal}"
    --cpus-per-task="${MELT_CPUS:-8}"
    --mem="${MELT_MEM:-64G}"
)
