#!/usr/bin/env bash
# convert-ds41-iq2xxs.sh RELEASE_DIR IMATRIX [--plan-only]: the official DeepSeek-V4.1-Flash release -> the IQ2_XXS
# Radiance container (data/recipes/deepseek41-iq2xxs.recipe: every trunk routed expert iq2_xxs, drafter experts q8_0).
#   RELEASE_DIR  the release prepared by scripts/make-ds41-overlay.sh (its shards + the two tensor fixups)
#   IMATRIX      an importance matrix for the trunk experts (iq2_xxs needs one), e.g. the merged imatrix that ships with
#                the Unsloth DeepSeek-V4.1-Flash GGUF
# Output: $MODELS_DIR/ds41-iq2xxs/ds41-iq2xxs.rad (~285 GB). Uses both GPUs: stop any running lane first.
# A RAM guard stops the converter if free memory drops below 15 GiB.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
set -a; source "${RADIANCE_ENV:-$HERE/radiance.env}"; set +a
REL=${1:?release dir}; IMX=${2:?imatrix}; MODE=${3:-}
export LD_LIBRARY_PATH="$ROCM_SDK/lib${ROCM_LIBS:+:$ROCM_LIBS/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -n "${ROCR_VISIBLE_DEVICES:-}" ] && export ROCR_VISIBLE_DEVICES
OUT=${OUT:-$MODELS_DIR/ds41-iq2xxs}; RECIPE=${RECIPE:-$ROOT/data/recipes/deepseek41-iq2xxs.recipe}
[ "$MODE" != --plan-only ] && pgrep -x radiance >/dev/null && { echo "a radiance process is running: stop the lane first"; exit 1; }
mkdir -p "$OUT"; LOG=$OUT/convert$( [ "$MODE" = --plan-only ] && echo -plan ).log
EXTRA=(--gpus ${GPUS:-0,1}); [ "$MODE" = --plan-only ] && EXTRA=(--plan-only)
"$RADIANCE_PREFIX/bin/rad-convert" "$REL" --arch deepseek41 --recipe "$RECIPE" --imatrix "$IMX" ${REUSE:+--reuse "$REUSE"} \
    --tokenizer "$REL/tokenizer.json" --chat-template "$REL/chat_template.jinja" "${EXTRA[@]}" \
    -o "$OUT/$(basename "$OUT").rad" > "$LOG" 2>&1 &
P=$!; echo "rad-convert pid $P, log $LOG"
while kill -0 $P 2>/dev/null; do
  avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt 15 ]; then echo "RAM GUARD: ${avail} GiB free, stopping rad-convert" | tee -a "$LOG"; kill -TERM $P; sleep 5; kill -KILL $P 2>/dev/null; exit 3; fi
  sleep 2
done
wait $P; rc=$?; echo "rad-convert rc=$rc" | tee -a "$LOG"; exit $rc
