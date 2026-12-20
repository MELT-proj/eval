#!/bin/bash
#
# Full OOD-baselines run on monica (no SLURM): two queues, one per A5000, each running its models one
# after another. Each queue first does every benchmark except FALAR (AMI, MCIF, ITALIC, OUVIA) for all
# its models, then FALAR (100 h of audio, most of the run) for the same models; then the post-hoc
# scoring (MCIF official COMET for mcif-chunked-st).
#
#   screen -S ood -L -Logfile /data1/calvo/logs/ood-run/main.screen.log infra/runners/run_ood_monica.sh
#   (detach: Ctrl-a d; back: screen -r ood)  -- or the same with tmux
#   tail -f /data1/calvo/logs/ood-run/queue-gpu*.log       # or just read the logs, from anywhere
#   .venv/bin/python scripts/evaluate.py status configs/eval/ood-baselines.yaml --site monica
#
# Safe to rerun: `evaluate.py run` skips slices that already have a successful log, so after a crash
# or a Ctrl-C the same command resumes where it stopped. Not run here (do not fit a 24 GB GPU; they
# run on bocconi): Qwen3-Omni, Gemma-4-12B and DeSTA2.5-Audio.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
source infra/sites/monica.sh

CONFIG=configs/eval/ood-baselines.yaml
PY="$REPO/.venv/bin/python"   # the main venv: models without `venv:` (whisper, canary) run in it
LOGS=/data1/calvo/logs/ood-run
mkdir -p "$LOGS"

# Roughly balanced by the work still pending (qwen3-asr, voxtral, cohere, gemma-e4b and most of whisper
# already ran everything but FALAR on 2026-12-20; their slices are skipped as done).
QUEUE_GPU0=(qwen3-asr-1.7b canary-1b-v2 voxtral-mini-3b phi-4-multimodal-instruct)
QUEUE_GPU1=(whisper-large-v3 cohere-transcribe gemma-4-e4b-it azeros apertus-1.5-8b)
FIRST=(ami-test mcif-chunked-asr mcif-chunked-st italic-test ouvia-test)
LAST=(falar-test)

run_model() {  # gpu tag model benchmarks...
    local gpu="$1" tag="$2" m="$3"; shift 3
    echo "[$(date '+%F %T')] gpu$gpu: start $m ($tag)"
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/evaluate.py run "$CONFIG" --local --models "$m" \
        --benchmarks "$@" >> "$LOGS/$m.$tag.log" 2>&1
    echo "[$(date '+%F %T')] gpu$gpu: $m ($tag) exit $?"
}

run_queue() {  # gpu models...
    local gpu="$1"; shift
    local m
    for m in "$@"; do run_model "$gpu" main "$m" "${FIRST[@]}"; done
    for m in "$@"; do run_model "$gpu" falar "$m" "${LAST[@]}"; done
}

echo "[$(date '+%F %T')] OOD run on $(hostname); logs in $LOGS"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader

run_queue 0 "${QUEUE_GPU0[@]}" > "$LOGS/queue-gpu0.log" 2>&1 &
pid0=$!
run_queue 1 "${QUEUE_GPU1[@]}" > "$LOGS/queue-gpu1.log" 2>&1 &
pid1=$!
wait "$pid0" "$pid1"
cat "$LOGS/queue-gpu0.log" "$LOGS/queue-gpu1.log"

echo "[$(date '+%F %T')] post-hoc scoring"
CUDA_VISIBLE_DEVICES=0 "$PY" scripts/evaluate.py score "$CONFIG" --local \
    --models "${QUEUE_GPU0[@]}" "${QUEUE_GPU1[@]}" > "$LOGS/score.log" 2>&1
echo "[$(date '+%F %T')] score exit $?"

"$PY" scripts/evaluate.py status "$CONFIG" 2>&1 | tail -40
echo "[$(date '+%F %T')] done"
