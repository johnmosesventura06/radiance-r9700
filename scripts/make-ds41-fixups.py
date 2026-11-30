# make-ds41-fixups.py RELEASE_DIR ENGRAM_TABLES OUT: the two tensor fixups the DeepSeek-V4.1-Flash release needs before
# rad-convert (see make-ds41-overlay.sh).
# 1) Engram tables in the RELEASE layout the deepseek41 plugin reads (one row per Engram layer): engram_tables.py writes
#    them flat (the GGUF layout), so layer_multipliers [8]->[2,4], head_vocab_sizes/head_offsets [48]->[2,24].
# 2) vision.patch_embed.proj.weight zero-padded 588->592 input columns (the plugin declares K rounded up to 8 because
#    gemm_nt_bias stages 8-wide; nothing in the release path pads the checkpoint tensor).
import json, sys, numpy as np
from safetensors import safe_open
rel, eng, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(f"{rel}/config.json")); tc = cfg.get("text_config", cfg)
nl = len(tc["engram_layer_ids"])
t = {}
with safe_open(eng, "np") as f:
    for k in f.keys(): t[k] = f.get_tensor(k)
m = t["engram.layer_multipliers"]; t["engram.layer_multipliers"] = m.reshape(nl, m.size // nl)
for k in ("engram.head_vocab_sizes", "engram.head_offsets"):
    v = t[k]; t[k] = v.reshape(nl, v.size // nl)
idx = json.load(open(f"{rel}/model.safetensors.index.json"))["weight_map"]
pn = "vision.patch_embed.proj.weight"
import torch
from safetensors.torch import save_file as save_pt
with safe_open(f"{rel}/{idx[pn]}", "pt") as f:
    w = f.get_tensor(pn)
w2 = w.reshape(w.shape[0], -1); K = w2.shape[1]; Kp = (K + 7) & ~7
w3 = torch.zeros(w2.shape[0], Kp, dtype=w2.dtype); w3[:, :K] = w2
tt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in t.items()}; tt[pn] = w3.contiguous()
save_pt(tt, out); print("wrote", out, {k: tuple(v.shape) for k, v in tt.items()})
