#!/bin/bash
#
# Create (or repair) every Python environment used by the SpeechVal baselines.
#
#   infra/setup/baselines_venvs.sh [--site bocconi] [--recreate] [--check]
#
# The environments, and who uses them:
#
#   $VENV_PATH                 qwen2_audio, qwen3_omni, whisper, canary
#                              (+ SMURF when ../speechllm is present)
#   $MELT_VENV_PATH            MELT, cohere_transcribe, gemma4, voxtral
#   $DESTA_VENV_PATH           desta25
#   $APERTUS_VENV_PATH         apertus
#   $AZEROS_VENV_PATH          azeros (+ the pinned Auden checkout)
#   $PHI4_VENV_PATH            phi4_multimodal
#   $METRICS_VENV_PATH         MetricX / COMET / MCIF post-hoc scorers
#
# It also caches Silero-VAD for DeSTA and stages sacrebleu's flores200
# SentencePiece model for spBLEU. Model weights are not downloaded here.
#
# Run from the repo root, on a login node with internet.
# All scratch paths come from the site file (i.e., works for another site that defines the same variables).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SITE="bocconi"
RECREATE=0
CHECK_ONLY=0

usage() {
    sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

warn() {
    echo "WARNING: $*" >&2
}

while (($#)); do
    case "$1" in
        --site)
            [[ $# -ge 2 ]] || die "--site needs a value"
            SITE="$2"
            shift 2
            ;;
        --recreate)
            RECREATE=1
            shift
            ;;
        --check)
            CHECK_ONLY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

((CHECK_ONLY && RECREATE)) && die "--check and --recreate cannot be combined"

[[ -f pyproject.toml && -d melteval ]] || die "run this from the melt-eval repo root"
[[ -f "infra/sites/${SITE}.sh" ]] || die "no site file: infra/sites/${SITE}.sh"

# shellcheck disable=SC1090
source "infra/sites/${SITE}.sh"

for var in VENV_PATH MELT_VENV_PATH DESTA_VENV_PATH APERTUS_VENV_PATH \
           AZEROS_VENV_PATH PHI4_VENV_PATH METRICS_VENV_PATH SACREBLEU; do
    [[ -n "${!var:-}" ]] || die "site ${SITE} does not set ${var}"
done

venv_dir() {
    local activate="$1"
    [[ "$activate" == */bin/activate ]] || die "expected a venv activate path, got: $activate"
    printf '%s\n' "${activate%/bin/activate}"
}

MAIN_DIR="$(venv_dir "$VENV_PATH")"
MELT_DIR="$(venv_dir "$MELT_VENV_PATH")"
DESTA_DIR="$(venv_dir "$DESTA_VENV_PATH")"
APERTUS_DIR="$(venv_dir "$APERTUS_VENV_PATH")"
AZEROS_DIR="$(venv_dir "$AZEROS_VENV_PATH")"
PHI_DIR="$(venv_dir "$PHI4_VENV_PATH")"
METRICS_DIR="$(venv_dir "$METRICS_VENV_PATH")"

# The site may point several providers at one venv (currently Cohere, Gemma and
# Voxtral use the MELT venv). If a future site overrides one of them, say so
# instead of silently building the wrong environment.
for var in COHERE_VENV_PATH GEMMA_VENV_PATH VOXTRAL_VENV_PATH; do
    if [[ -n "${!var:-}" ]]; then
        other="$(venv_dir "${!var}")"
        [[ "$other" == "$MELT_DIR" ]] || warn "${var}=${other} is not the MELT venv; this script only builds ${MELT_DIR}"
    fi
done

SPEECHLLM_DIR="${SPEECHLLM_DIR:-$REPO_ROOT/../speechllm}"
TRAINING_DIR="${TRAINING_DIR:-$REPO_ROOT/../training}"
DESTA_REPO="${DESTA_REPO:-$HOME/repos/DeSTA2.5-Audio}"
DESTA_COMMIT="${DESTA_COMMIT:-e9b28ffd97c559eb178096b853321a1bbe5d97cf}"
AUDEN_REPO="${AUDEN_REPO:-$HOME/repos/Auden}"
AUDEN_COMMIT="${AUDEN_COMMIT:-2f78687c446a946ff09e2ffd4335125b82baec32}"
AUDEN_AZEROS_DIR="${AUDEN_AZEROS_DIR:-$AUDEN_REPO/examples/azeros}"

# k2 is not a PyPI package; this wheel matches the torch/cu126 pair in the
# AZeroS venv. Override K2_WHEEL on a machine with a different torch build.
K2_WHEEL="${K2_WHEEL:-https://huggingface.co/csukuangfj/k2/resolve/main/ubuntu-cuda/k2-1.24.4.dev20250715+cuda12.6.torch2.7.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl}"

SPM_URL="https://tinyurl.com/flores200sacrebleuspm"
SPM_SHA256="14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a"
SPM_PATH="${SACREBLEU}/models/flores200sacrebleuspm"

if (( ! CHECK_ONLY )); then
    command -v uv >/dev/null 2>&1 || die "uv not found in PATH (see README.md, Install)"
    command -v git >/dev/null 2>&1 || die "git not found in PATH"
    command -v curl >/dev/null 2>&1 || die "curl not found in PATH"
    command -v sha256sum >/dev/null 2>&1 || die "sha256sum not found in PATH"
fi

pip_install() {
    local dir="$1"
    shift
    VIRTUAL_ENV="$dir" uv pip install "$@"
}

ensure_venv() {
    local dir="$1"
    if ((RECREATE)) && [[ -d "$dir" ]]; then
        echo "[venv] removing $dir (--recreate)"
        rm -rf "$dir"
    fi
    if [[ -x "$dir/bin/python" ]]; then
        echo "[venv] reusing $dir"
    else
        echo "[venv] creating $dir"
        mkdir -p "$(dirname "$dir")"
        unset UV_PYTHON_INSTALL_DIR
        uv venv --python 3.12 --python-preference only-managed "$dir"
    fi
}

ensure_scratch_venv() {
    local dir="$1"
    # Keep the interpreter next to a scratch venv, not in ~/.local/share/uv:
    # a compute node may not mount the home directory that built it.
    export UV_PYTHON_INSTALL_DIR="$(dirname "$dir")/uv-python"
    ensure_venv "$dir"
    unset UV_PYTHON_INSTALL_DIR
}

sync_checkout() {
    local url="$1" dir="$2" commit="$3"
    if [[ ! -d "$dir/.git" ]]; then
        echo "[git] cloning $url -> $dir"
        mkdir -p "$(dirname "$dir")"
        git clone --quiet "$url" "$dir"
    else
        echo "[git] reusing $dir"
    fi
    git -C "$dir" fetch --quiet origin
    echo "[git] $dir @ ${commit:0:12}"
    git -C "$dir" checkout --quiet --detach "$commit"
}

build_main() {
    echo
    echo "== main baseline venv (qwen2/qwen3/whisper/canary) =="
    ensure_venv "$MAIN_DIR"

    if [[ -d "$SPEECHLLM_DIR" ]]; then
        echo "[main] SMURF stack from $SPEECHLLM_DIR"
        pip_install "$MAIN_DIR" -e "$SPEECHLLM_DIR" --override "$REPO_ROOT/smurf_overrides.txt"
        pip_install "$MAIN_DIR" -r "$REPO_ROOT/smurf_overrides.txt"
    else
        warn "no $SPEECHLLM_DIR: building a baseline-only main venv (SMURF will not run here)"
        pip_install "$MAIN_DIR" \
            "torch==2.13.0" "transformers==4.57.6" \
            "nemo_toolkit[asr]==2.7.3" "numpy<2" "peft" "scipy>=1.11"
    fi

    # Qwen3-Omni is checked against 4.57.6; keep it pinned after the SMURF
    # install, whose own requirements leave transformers unconstrained.
    pip_install "$MAIN_DIR" "transformers==4.57.6" -e ".[hf,metrics]" pandas openpyxl
}

build_melt() {
    echo
    echo "== transformers-5 venv (MELT/Cohere/Gemma/Voxtral/Qwen3-ASR; needs transformers>=5.13) =="
    [[ -d "$TRAINING_DIR" ]] || die ".[shar] needs the sibling training checkout at $TRAINING_DIR"
    ensure_venv "$MELT_DIR"

    pip_install "$MELT_DIR" --prerelease=allow -e ".[shar,hf,metrics]"

    # Gemma 4's processor imports torchvision; keep the wheel on the same
    # torch/cu126 build as the MELT venv.
    pip_install "$MELT_DIR" \
        --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple \
        "torchvision==0.24.1"

    # Voxtral's processor tokenizes through mistral-common. openpyxl is for
    # `evaluate.py report`; pytest/ruff are the repo's dev tools.
    pip_install "$MELT_DIR" "mistral-common[audio]>=1.8.1" openpyxl pytest ruff
}

build_desta() {
    echo
    echo "== DeSTA2.5 venv =="
    ensure_venv "$DESTA_DIR"
    pip_install "$DESTA_DIR" -e ".[hf,metrics]" "torch==2.14.1" "transformers==4.57.6"

    sync_checkout https://github.com/kehanlu/DeSTA2.5-Audio.git "$DESTA_REPO" "$DESTA_COMMIT"
    pip_install "$DESTA_DIR" -e "$DESTA_REPO"
    # The metrics extra already pins this; repeat it because Desta's resolver
    # can pull 0.2.3, whose protobuf use breaks COMET's protobuf<5 pin.
    pip_install "$DESTA_DIR" "sentencepiece==0.2.2"

    # Silero-VAD is loaded by torch.hub inside the model; a batch job cannot
    # answer its trust prompt, so cache it once here. CPU-only.
    echo "[desta] caching Silero-VAD"
    "$DESTA_DIR/bin/python" - <<'PY'
import torch
torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
print("Silero-VAD cached")
PY
}

build_apertus() {
    echo
    echo "== Apertus venv =="
    ensure_venv "$APERTUS_DIR"
    pip_install "$APERTUS_DIR" --prerelease=allow -e ".[hf,metrics]" librosa soundfile \
        "torch==2.15.0" \
        "transformers[torch,vision] @ git+https://github.com/swiss-ai/transformers.git@3797303dda74844e3d1f8977ff5518bb91f818b4"
}

build_azeros() {
    echo
    echo "== AZeroS venv =="
    ensure_venv "$AZEROS_DIR"
    pip_install "$AZEROS_DIR" -e ".[hf,metrics]" soundfile \
        "torch==2.7.1" "torchaudio==2.7.1" "transformers==4.57.6"

    sync_checkout https://github.com/AudenAI/Auden.git "$AUDEN_REPO" "$AUDEN_COMMIT"
    pip_install "$AZEROS_DIR" -e "$AUDEN_REPO"

    # The provider imports Auden's examples/azeros directly; keep the site
    # variable (and therefore -M auden_dir default) in sync with the checkout.
    [[ "$AUDEN_AZEROS_DIR" == "$AUDEN_REPO/examples/azeros" ]] || \
        warn "AUDEN_AZEROS_DIR=$AUDEN_AZEROS_DIR differs from $AUDEN_REPO/examples/azeros"
    if [[ ! -f "$AUDEN_AZEROS_DIR/model.py" ]]; then
        die "Auden checkout is missing $AUDEN_AZEROS_DIR/model.py"
    fi

    echo "[azeros] installing k2 (${K2_WHEEL##*/})"
    pip_install "$AZEROS_DIR" "$K2_WHEEL" || \
        warn "k2 install failed; the provider may still import, but Zipformer features may not run"
}

build_phi() {
    echo
    echo "== Phi-4-multimodal venv =="
    ensure_scratch_venv "$PHI_DIR"
    pip_install "$PHI_DIR" -e ".[hf,metrics]" \
        "torch==2.6.0" "torchvision==0.21.0" \
        "transformers==4.48.2" "peft==0.14.0" \
        "backoff" "scipy"
}

build_metrics() {
    echo
    echo "== post-hoc metrics venv =="
    if ((RECREATE)) || [[ ! -x "$METRICS_DIR/bin/python" ]]; then
        "$REPO_ROOT/infra/setup/metrics_venv.sh" "$METRICS_DIR"
    else
        echo "[metrics] reusing $METRICS_DIR (use --recreate to rebuild it)"
    fi
}

stage_spm() {
    echo
    echo "== spBLEU SentencePiece model =="
    mkdir -p "$(dirname "$SPM_PATH")"
    if [[ ! -f "$SPM_PATH" ]]; then
        echo "[spm] downloading $SPM_PATH"
        curl -L --fail --silent --show-error -o "$SPM_PATH" "$SPM_URL"
    else
        echo "[spm] reusing $SPM_PATH"
    fi
    echo "${SPM_SHA256}  ${SPM_PATH}" | sha256sum -c -
}

check_all() {
    echo
    echo "== import checks =="

    "$MAIN_DIR/bin/python" - <<'PY'
import inspect_ai, torch, transformers
import nemo.collections.asr as asr
from nemo.collections.asr.models import EncDecMultiTaskModel  # noqa: F401
print("main:", "torch", torch.__version__, "transformers", transformers.__version__, "inspect", inspect_ai.__version__)
PY

    "$MELT_DIR/bin/python" - <<'PY'
import torch, transformers, torchvision, mistral_common
import melt, lhotse
print("melt:", "torch", torch.__version__, "transformers", transformers.__version__, "lhotse", lhotse.__version__)
print("voxtral deps:", "mistral-common", mistral_common.__version__, "torchvision", torchvision.__version__)
PY

    "$DESTA_DIR/bin/python" - <<'PY'
import torch, transformers, sentencepiece
import desta
print("desta:", "torch", torch.__version__, "transformers", transformers.__version__)
PY

    "$APERTUS_DIR/bin/python" - <<'PY'
import torch, transformers
print("apertus:", "torch", torch.__version__, "transformers", transformers.__version__)
PY

    AUDEN_AZEROS_DIR="$AUDEN_AZEROS_DIR" "$AZEROS_DIR/bin/python" - <<'PY'
import os
import numpy, torch
from melteval.providers.azeros import import_model_class
cls = import_model_class(os.environ["AUDEN_AZEROS_DIR"])
print("azeros:", "torch", torch.__version__, "numpy", numpy.__version__, cls.__name__)
PY

    "$PHI_DIR/bin/python" - <<'PY'
import backoff, peft, torch, torchvision, transformers
print("phi4:", "torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
PY

    "$METRICS_DIR/bin/python" - <<'PY'
import comet, mcif, mweralign, sentencepiece
from mcif.evaluation import score_asr, score_st, score_sqa  # noqa: F401
print("metrics:", "comet", comet.__version__, "sentencepiece", sentencepiece.__version__)
PY

    "$METRICS_DIR/bin/python" - "$SPM_PATH" <<'PY'
import sys
import sentencepiece
sentencepiece.SentencePieceProcessor().Load(sys.argv[1])
print("spBLEU model loads:", sys.argv[1])
PY
}

if ((CHECK_ONLY)); then
    for dir in "$MAIN_DIR" "$MELT_DIR" "$DESTA_DIR" "$APERTUS_DIR" "$AZEROS_DIR" "$PHI_DIR" "$METRICS_DIR"; do
        [[ -x "$dir/bin/python" ]] || die "missing venv: $dir (run without --check first)"
    done
    [[ -f "$SPM_PATH" ]] || die "missing spBLEU model: $SPM_PATH (run without --check first)"
    check_all
    exit 0
fi

mkdir -p "$HF_HOME"

build_main
build_melt
build_desta
build_apertus
build_azeros
build_phi
build_metrics
stage_spm
check_all

cat <<EOF

All baseline environments are ready.

  main      $MAIN_DIR
  melt      $MELT_DIR
  desta     $DESTA_DIR
  apertus   $APERTUS_DIR
  azeros    $AZEROS_DIR
  phi4      $PHI_DIR
  metrics   $METRICS_DIR
  spBLEU    $SPM_PATH

Next, prefetch the model weights and benchmark splits (login node, internet):
  .venv-melt/bin/python scripts/evaluate.py prefetch \\
      configs/eval/speechval-test-baselines.yaml --site ${SITE}

Then plan and run:
  .venv-melt/bin/python scripts/evaluate.py plan \\
      configs/eval/speechval-test-baselines.yaml --site ${SITE}
  .venv-melt/bin/python scripts/evaluate.py run \\
      configs/eval/speechval-test-baselines.yaml --site ${SITE} --wait
EOF
