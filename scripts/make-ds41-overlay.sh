#!/usr/bin/env bash
# make-ds41-overlay.sh RELEASE_DIR ENGRAM_TABLES OVERLAY_DIR: a converter-ready view of the official DeepSeek-V4.1-Flash
# release. Two tensors need fixing before rad-convert reads the release path:
#   1) the Engram tables (data/engram_tables.py writes them flat, the GGUF layout) reshaped to one row per Engram layer,
#      the layout the deepseek41 plugin reads on the release path;
#   2) vision.patch_embed.proj.weight zero-padded from 588 to 592 input columns (the plugin rounds K up to 8).
# OVERLAY_DIR gets symlinks to the release's files, a fixups.safetensors (scripts/make-ds41-fixups.py), and an index that
# sends the fixed tensors to it.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REL=${1:?release dir}; ENG=${2:?engram tables .safetensors}; OV=${3:?overlay dir}
mkdir -p "$OV"
for f in "$REL"/*; do ln -sf "$(readlink -f "$f")" "$OV/$(basename "$f")"; done
rm -f "$OV/model.safetensors.index.json"
python3 "$HERE/make-ds41-fixups.py" "$REL" "$ENG" "$OV/fixups.safetensors"
python3 - "$REL" "$OV" <<'PY'
import json, sys
from safetensors import safe_open
rel, ov = sys.argv[1], sys.argv[2]
idx = json.load(open(f"{rel}/model.safetensors.index.json"))
with safe_open(f"{ov}/fixups.safetensors", "np") as f:
    for k in f.keys(): idx["weight_map"][k] = "fixups.safetensors"
json.dump(idx, open(f"{ov}/model.safetensors.index.json", "w"), indent=1)
print("index:", len(idx["weight_map"]), "tensors")
PY
