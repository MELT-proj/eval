#!/usr/bin/env bash
# The Fondue anneal battery: evaluate every kept checkpoint of the two anneal
# families (synth / no-synth) on speechval-dev, through scripts/fondue_checkpoint.sh
# (three packs + MetricX per checkpoint) on the artemis scheduler.
#
#   scripts/fondue_anneal_battery.sh --dry-run   # print lanes and gates, run nothing
#   scripts/fondue_anneal_battery.sh             # run all four lanes until done
#
# Four lanes: each family split into its paired steps (evaluated at equal step
# across families, first) and its tail steps. A lane is sequential; the four
# lanes are concurrent (at most four a6000 packs in flight). Re-running the
# battery is safe: the scheduler only ever submits slices without a successful
# log, and the model entries it adds are idempotent.
#
# Gates, checked before each checkpoint launch:
#   - the checkpoint folder carries a `.verified` marker (the mn5 -> nyx copy
#     writes one per folder; ANNEAL-CHECKPOINTS-NOTE.md says only evaluate
#     folders that have one). A missing marker stops the lane loudly.
#   - the ssh ControlMaster socket answers. The artemis key needs a
#     passphrase, so nothing here may ever prompt; the socket is opened once
#     by hand:
#       ssh -M -S ~/.ssh/cm/artemis.sock -fN artemis
#
# Every model entry is added to the campaign config up front, one at a time,
# before any lane starts: concurrent lanes then only rewrite entries that
# already exist, and the scheduler's atomic rewrite makes that race-free.
#
# Environment overrides:
#   MELT_SITE         host to drive over ssh            (default: artemis)
#   MELT_SSH_SOCKET   ControlMaster socket             (default: ~/.ssh/cm/artemis.sock)
#   MELT_ANNEAL_LOGS  lane logs                         (default: /mnt/scratch-nyx/giuseppe/fondue-anneal-eval)
#   EVAL_ROOT         campaign output root              (default: /mnt/scratch-artemis/giuseppe/melt-data/eval-runs)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE="${MELT_SITE:-artemis}"
SOCKET="${MELT_SSH_SOCKET:-$HOME/.ssh/cm/artemis.sock}"
LOG_ROOT="${MELT_ANNEAL_LOGS:-/mnt/scratch-nyx/giuseppe/fondue-anneal-eval}"
EVAL_ROOT="${EVAL_ROOT:-/mnt/scratch-artemis/giuseppe/melt-data/eval-runs}"

SYNTH_ROOT="${MELT_ANNEAL_SYNTH_ROOT:-/mnt/scratch-nyx/giuseppe/fondue-anneal-keep}"
NOSYNTH_ROOT="${MELT_ANNEAL_NOSYNTH_ROOT:-/mnt/scratch-nyx/giuseppe/anneal-nosynth-keep}"
# The per-checkpoint scheduler. The override exists so tests can stub it.
SCHEDULER="${MELT_ANNEAL_SCHEDULER:-$REPO/scripts/fondue_checkpoint.sh}"
# Steps both families share: the equal-step pairs, scheduled first.
SYNTH_PAIRS=(56000 57000 61000 63000 64000)
SYNTH_TAILS=(62000 65000 66000 67000)
NOSYNTH_PAIRS=(56000 57000 61000 63000 64000)
NOSYNTH_TAILS=(58000 59000 60000)

usage() {
  sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 2
}

case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  -h|--help) usage ;;
  "") ;;
  *) echo "unknown option: $1" >&2; usage ;;
esac

config_for() {
  # The campaign's INPUT config. Deliberately not config.yaml: evaluate.py
  # rewrites <output_dir>/config.yaml as its own snapshot (non-atomically),
  # so the file the scheduler edits must be a different one.
  echo "$EVAL_ROOT/speechval-fondue-anneal-$1/campaign.yaml"
}

# One checkpoint, gated and scheduled. Runs in the caller's lane.
# Extra arguments (e.g. --config-only) reach the scheduler untouched.
schedule_one() {
  local family="$1" root="$2" step="$3"
  shift 3
  MELT_FONDUE_CONFIG="$(config_for "$family")" MELT_FONDUE_CKPT_ROOT="$root" \
    MELT_MODEL_PREFIX="fondue-anneal-$family" MELT_SSH_SOCKET="$SOCKET" \
    "$SCHEDULER" "$step" "$@"
}

# One lane: a family and an ordered list of steps, one checkpoint at a time.
# Exit 0 = every checkpoint finished; 1 = a checkpoint did not finish cleanly;
# 42 = a gate stopped the lane (never a silent skip).
lane() {
  local family="$1" root="$2" lane_name="$3"
  shift 3
  local config rc=0 step ckpt
  config="$(config_for "$family")"
  for step in "$@"; do
    ckpt="${root}/checkpoint-${step}"
    echo
    echo "== ${family}/${lane_name}: checkpoint-${step} (${ckpt})"
    if [[ ! -f "${ckpt}/.verified" ]]; then
      echo "checkpoint-${step} has no .verified marker; copy from mn5 still running or failed — stopping this lane" >&2
      return 42
    fi
    if ! ssh -S "$SOCKET" -O check "$SITE" >/dev/null 2>&1; then
      echo "ssh socket ${SOCKET} is not answering; reopen it (ssh -M -S ${SOCKET} -fN ${SITE}) — stopping this lane" >&2
      return 42
    fi
    if ! schedule_one "$family" "$root" "$step"; then
      echo "checkpoint-${step} did not finish cleanly after its rounds; moving on to the next one" >&2
      rc=1
    fi
  done
  return "$rc"
}

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  if ssh -S "$SOCKET" -O check "$SITE" >/dev/null 2>&1; then
    echo "socket: ${SOCKET} — live"
  else
    echo "socket: ${SOCKET} — NOT ANSWERING (open it: ssh -M -S ${SOCKET} -fN ${SITE})"
  fi
  for spec in \
    "synth $SYNTH_ROOT pairs ${SYNTH_PAIRS[*]}" \
    "synth $SYNTH_ROOT tails ${SYNTH_TAILS[*]}" \
    "nosynth $NOSYNTH_ROOT pairs ${NOSYNTH_PAIRS[*]}" \
    "nosynth $NOSYNTH_ROOT tails ${NOSYNTH_TAILS[*]}"; do
    read -r family root lane_name steps <<<"$spec"
    echo "-- lane ${family}/${lane_name} (log: ${LOG_ROOT}/lane-${family}-${lane_name}.log)"
    echo "   config: $(config_for "$family")"
    for step in $steps; do
      ckpt="${root}/checkpoint-${step}"
      if [[ -f "${ckpt}/.verified" ]]; then
        echo "   ${step}  ${ckpt}  .verified present"
      else
        echo "   ${step}  ${ckpt}  .verified MISSING — the lane will stop here"
      fi
    done
  done
  exit 0
fi

mkdir -p "$LOG_ROOT"

# Add every model entry first, one invocation at a time, so no two concurrent
# lanes ever introduce an entry the other has not seen. Steps whose folder is
# not on disk yet are skipped here; their lane adds the entry when it reaches
# them (and stops unless the folder is verified by then).
echo "== pre-adding model entries"
for step in "${SYNTH_PAIRS[@]}" "${SYNTH_TAILS[@]}"; do
  if [[ -d "${SYNTH_ROOT}/checkpoint-${step}" ]]; then
    schedule_one synth "$SYNTH_ROOT" "$step" --config-only >/dev/null
    echo "synth ${step}: entry ready"
  fi
done
for step in "${NOSYNTH_PAIRS[@]}" "${NOSYNTH_TAILS[@]}"; do
  if [[ -d "${NOSYNTH_ROOT}/checkpoint-${step}" ]]; then
    schedule_one nosynth "$NOSYNTH_ROOT" "$step" --config-only >/dev/null
    echo "nosynth ${step}: entry ready"
  fi
done

echo "== launching four lanes (logs under ${LOG_ROOT})"
PIDS=()
LABELS=()
lane synth "$SYNTH_ROOT" pairs "${SYNTH_PAIRS[@]}" >"${LOG_ROOT}/lane-synth-pairs.log" 2>&1 &
PIDS+=($!); LABELS+=("synth/pairs")
lane synth "$SYNTH_ROOT" tails "${SYNTH_TAILS[@]}" >"${LOG_ROOT}/lane-synth-tails.log" 2>&1 &
PIDS+=($!); LABELS+=("synth/tails")
lane nosynth "$NOSYNTH_ROOT" pairs "${NOSYNTH_PAIRS[@]}" >"${LOG_ROOT}/lane-nosynth-pairs.log" 2>&1 &
PIDS+=($!); LABELS+=("nosynth/pairs")
lane nosynth "$NOSYNTH_ROOT" tails "${NOSYNTH_TAILS[@]}" >"${LOG_ROOT}/lane-nosynth-tails.log" 2>&1 &
PIDS+=($!); LABELS+=("nosynth/tails")

status=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "== lane ${LABELS[$i]}: every checkpoint finished"
  else
    rc=$?
    status=1
    case "$rc" in
      42) echo "== lane ${LABELS[$i]}: STOPPED ON A GATE — see ${LOG_ROOT}/lane-*.log" ;;
      *) echo "== lane ${LABELS[$i]}: some checkpoints did not finish cleanly — see ${LOG_ROOT}/lane-*.log" ;;
    esac
  fi
done
exit "$status"
