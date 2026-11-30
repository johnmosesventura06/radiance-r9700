#!/usr/bin/env bash
# convert-heretic-q8.sh HERETIC_BF16_DIR STOCK_IQR_V4_RAD: the Heretic TRUE-Q8 container from the bf16 Heretic-2 checkpoint,
# reusing every weight it did not edit from the stock Qwen3.8-Flash-Next IQR-V4 container (data/recipes/qwen38-*).
# CPU only (no GPU needed). Output: $MODELS_DIR/heretic2-i8x/heretic2-i8x.rad (~169 GiB, ~30 min on a 16-core CPU).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
set -a; source "${RADIANCE_ENV:-$HERE/radiance.env}"; set +a
SRC=${1:?heretic-2 bf16 checkpoint dir}; STOCK=${2:?stock IQR-V4 .rad}
export LD_LIBRARY_PATH="$ROCM_SDK/lib${ROCM_LIBS:+:$ROCM_LIBS/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCR_VISIBLE_DEVICES=none HIP_VISIBLE_DEVICES=-1
OUT=$MODELS_DIR/heretic2-i8x; mkdir -p "$OUT"
cd "$ROOT/data/recipes"
nice -n 10 "$RADIANCE_PREFIX/bin/rad-convert" "$SRC" --recipe qwen38-flash-next-heretic2-i8x.recipe --reuse "$STOCK" \
    --changed qwen38-flash-next-heretic2-changed.txt -o "$OUT/heretic2-i8x.rad"
