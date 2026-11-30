#!/usr/bin/env bash
# convert-ds41-iq2xxs-drafter.sh RELEASE_DIR IMATRIX [--plan-only]: the served container, ds41-iq2xxs-d2: the IQ2 container
# with the DSpark drafter's routed experts at iq2_xxs too (data/recipes/deepseek41-iq2xxs-d2.recipe), so the whole
# drafter fits in VRAM. Every other weight is copied from ds41-iq2xxs.rad (--reuse), not quantised again.
#   IMATRIX  the trunk imatrix extended with the drafter's entries: scripts/make-drafter-imatrix.py
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
set -a; source "${RADIANCE_ENV:-$HERE/radiance.env}"; set +a
export OUT=$MODELS_DIR/ds41-iq2xxs-d2 RECIPE=$ROOT/data/recipes/deepseek41-iq2xxs-d2.recipe
export REUSE=$MODELS_DIR/ds41-iq2xxs/ds41-iq2xxs.rad
[ -f "$REUSE" ] || { echo "convert ds41-iq2xxs first (scripts/convert-ds41-iq2xxs.sh)"; exit 1; }
exec "$HERE/convert-ds41-iq2xxs.sh" "$@"
