# Bocconi "monica" workstation (monica.sm.unibocconi.it): 2x RTX A5000 24 GB, no SLURM.
#
# There is no scheduler here, so jobs run with `scripts/evaluate.py run|score --local`. `--local`
# does not load a site file, so source this one in the shell first:
#
#   source infra/sites/monica.sh
#   .venv/bin/python scripts/evaluate.py plan configs/eval/ood-baselines.yaml --site monica
#   .venv/bin/python scripts/evaluate.py run  configs/eval/ood-baselines.yaml --local --limit 5 --models <m>
#
# (`plan` and `prefetch` accept `--site monica`: they only read the variables.) The machine is shared:
# check `nvidia-smi` before a run. 24 GB per GPU: Qwen3-Omni, Gemma-4-12B and DeSTA2.5 run on bocconi.
#
# `/` is small and nearly full; everything sizeable lives on /data1 (3 TB). ~/.cache/huggingface is
# already a symlink to the HF cache below.

_monica_root="/data1/${USER}"

# --- python environments ------------------------------------------------------
# The repo's own venv (torch 2.13/cu130, transformers 4.57.6, NeMo 2.7.3): Whisper, Canary, Qwen3-Omni.
export VENV_PATH="${VENV_PATH:-$HOME/repos/eval/.venv/bin/activate}"
# transformers-5 venv with melt-proj (../training) and lhotse: MELT, Qwen3-ASR, Cohere, Gemma 4, Voxtral.
export MELT_VENV_PATH="${MELT_VENV_PATH:-${_monica_root}/venvs/melt-tf5/bin/activate}"
export COHERE_VENV_PATH="${COHERE_VENV_PATH:-$MELT_VENV_PATH}"
export GEMMA_VENV_PATH="${GEMMA_VENV_PATH:-$MELT_VENV_PATH}"
export VOXTRAL_VENV_PATH="${VOXTRAL_VENV_PATH:-$MELT_VENV_PATH}"
export DESTA_VENV_PATH="${DESTA_VENV_PATH:-${_monica_root}/venvs/desta/bin/activate}"
export APERTUS_VENV_PATH="${APERTUS_VENV_PATH:-${_monica_root}/venvs/apertus/bin/activate}"
export AZEROS_VENV_PATH="${AZEROS_VENV_PATH:-${_monica_root}/venvs/azeros/bin/activate}"
export AUDEN_AZEROS_DIR="${AUDEN_AZEROS_DIR:-$HOME/repos/Auden/examples/azeros}"
export PHI4_VENV_PATH="${PHI4_VENV_PATH:-${_monica_root}/venvs/phi4/bin/activate}"
export METRICS_VENV_PATH="${METRICS_VENV_PATH:-${_monica_root}/venvs/metrics-eval/bin/activate}"

# --- storage --------------------------------------------------------------------
export HF_HOME="${HF_HOME:-${_monica_root}/huggingface}"
export SACREBLEU="${SACREBLEU:-${_monica_root}/sacrebleu}"
export OUTPUT_DIR="${OUTPUT_DIR:-${_monica_root}/eval-logs}"
export EVAL_ROOT="${EVAL_ROOT:-${_monica_root}/eval-runs}"
export TMPDIR="${TMPDIR:-${_monica_root}/tmp}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${TMPDIR}/triton}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${_monica_root}/uv-cache}"

# --- misc --------------------------------------------------------------------------
# transformers 5 swaps some layers for kernels fetched from the Hub (kernels-community/*) and checks
# each repo's publisher through the HF API on every model load; back-to-back loads got HTTP 429 and
# killed the slice. Use the in-library PyTorch implementations instead (no network, reproducible).
export USE_HUB_KERNELS="${USE_HUB_KERNELS:-NO}"

# --- corpora and frozen sets (configs/eval/suites/ood.yaml) -----------------------
# Shar trees downloaded from the MELT-proj HF org, indexed (scripts/index_shar.py) where needed.
export LOCAL_DATASETS_DIR="${LOCAL_DATASETS_DIR:-${_monica_root}/melt-data/shar}"
export FROZEN_ROOT="${FROZEN_ROOT:-${_monica_root}/frozen/ood}"
export ITALIC_TEST_SET="${ITALIC_TEST_SET:-$FROZEN_ROOT/italic-test}"
export OUVIA_TEST_SET="${OUVIA_TEST_SET:-$FROZEN_ROOT/ouvia-test}"
export FALAR_TEST_SET="${FALAR_TEST_SET:-$FROZEN_ROOT/falar-test}"

mkdir -p "$TMPDIR" 2>/dev/null || true
