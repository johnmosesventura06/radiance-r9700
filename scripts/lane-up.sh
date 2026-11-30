#!/usr/bin/env bash
# lane-up.sh LANE [--force]: start one lane of this fork on :8190, stopping the lane that runs.
#   LANE = deepseek-v41-iq2 | flashnext-iqr | heretic-q8 | off
# Reads scripts/radiance.env (copy radiance.env.example). Refuses while :8190 has open connections, unless --force.
# The config is lanes/<LANE>.yaml with its @PLACEHOLDERS@ filled in; the log is $RUN_DIR/radiance.log.
set -u
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
ENVF=${RADIANCE_ENV:-$HERE/radiance.env}
[ -f "$ENVF" ] || { echo "missing $ENVF (copy scripts/radiance.env.example)"; exit 1; }
set -a; source "$ENVF"; set +a
LANE=${1:-}; FORCE=${2:-}
case "$LANE" in deepseek-v41-iq2|flashnext-iqr|heretic-q8|off) ;; *) echo "usage: lane-up.sh deepseek-v41-iq2|flashnext-iqr|heretic-q8|off [--force]"; exit 2;; esac
n=$(ss -tnH state established "( sport = :8190 )" | wc -l)
[ "$n" -gt 0 ] && [ "$FORCE" != "--force" ] && { echo ":8190 has $n open connection(s); refusing (use --force)"; exit 1; }

# Stop whatever runs.
if pgrep -x radiance >/dev/null; then
  echo "stopping the running lane ..."
  pkill -TERM -x radiance
  for i in $(seq 180); do pgrep -x radiance >/dev/null || break; sleep 1; done
  pgrep -x radiance >/dev/null && { echo "the running lane did not stop within 3 min"; exit 1; }
fi
[ "$LANE" = off ] && { echo "lane off"; exit 0; }

# Runtime environment.
export LD_LIBRARY_PATH="$ROCM_SDK/lib${ROCM_LIBS:+:$ROCM_LIBS/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$RADIANCE_PREFIX/bin:$ROCM_SDK/bin:$PATH"
export GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100
[ -n "${ROCR_VISIBLE_DEVICES:-}" ] && export ROCR_VISIBLE_DEVICES
export RADIANCE_HOME="$RADIANCE_PREFIX/share/radiance"
unset RADIANCE_CPU_TAIL
case "$LANE" in
  deepseek-v41-iq2)
    # The decode settings this lane was measured with (README: DeepSeek-V4.1 lane).
    export RADIANCE_STAGE_DISK_TIER=1 RADIANCE_ARENA_LEVEL_MAX=256 RADIANCE_ARENA_QUIET=1
    export RADIANCE_DS41_COMP_ROWS=1 RADIANCE_DS41_SH_EARLY=1 RADIANCE_HOST_SPIN_US=3000
    export RADIANCE_DS41_DRAFT_LEVELS=1 ;;
  heretic-q8)
    export RADIANCE_CPU_TAIL=1 ;;
esac
ulimit -l unlimited 2>/dev/null || true

mkdir -p "$RUN_DIR" "$JOURNAL_DIR"
CFG="$RUN_DIR/$LANE.yaml"
sed -e "s|@MODELS_DIR@|$MODELS_DIR|g" -e "s|@JOURNAL_DIR@|$JOURNAL_DIR|g" -e "s|@TEMPLATE_DIR@|${TEMPLATE_DIR:-$MODELS_DIR}|g" \
    "$ROOT/lanes/$LANE.yaml" > "$CFG"
model=$(awk '/^ *model: /{print $2; exit}' "$CFG")
[ -f "$model" ] || { echo "model missing: $model"; exit 1; }
for p in $(ss -ltnpH "sport = :8190" | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u); do kill "$p"; done
echo "starting $LANE"
nohup setsid "$RADIANCE_PREFIX/bin/radiance" --config "$CFG" > "$RUN_DIR/radiance.log" 2>&1 < /dev/null &
echo "waiting for :8190 (the first boot of a lane can take minutes) ..."
for i in $(seq 450); do
  curl -sf -m 2 localhost:8190/health >/dev/null && { echo "RADIANCE READY ($LANE)"; exit 0; }
  pgrep -x radiance >/dev/null || { echo "radiance exited:"; tail -30 "$RUN_DIR/radiance.log"; exit 1; }
  sleep 2
done
echo "no health after 15 min; see $RUN_DIR/radiance.log"; exit 1
