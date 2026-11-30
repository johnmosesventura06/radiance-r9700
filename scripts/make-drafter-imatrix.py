# make-drafter-imatrix.py IMATRIX RELEASE_DIR OUT: the trunk imatrix plus importance entries for the DSpark drafter's
# routed experts (blk.40-42 = the release's mtp.0-2), which no imatrix run covers (the GGUFs ship no drafter); iq2_xxs
# refuses a weight without importance. A data-free proxy, the same for every expert of a stage:
#   gate_up (input = ffn_norm(x) = g * x / rms(x)):  in_sum2[i] = g_i^2   (the norm's gain dominates E[input_i^2])
#   down    (input = swiglu(gate) * up, no gain):    in_sum2[i] = 1       (uniform: the plain least-squares search)
# counts = 1. Everything else is carried through unchanged.
import sys, json, numpy as np, gguf
from safetensors import safe_open
im, rel, out = sys.argv[1:4]
r = gguf.GGUFReader(im)
tensors = {t.name: np.array(t.data, dtype=np.float32, copy=True) for t in r.tensors}
wm = json.load(open(rel + "/model.safetensors.index.json"))["weight_map"]
n_exp = 128
added = {}
for s in range(3):
    name = f"mtp.{s}.ffn_norm.weight"
    with safe_open(rel + "/" + wm[name], "pt") as f:
        g = f.get_tensor(name).float().numpy()
    l = 40 + s
    gu = np.tile((g.astype(np.float32) ** 2)[None, :], (n_exp, 1))            # [n_exp, 5120] -> gguf shape [5120, n_exp]
    dn = np.ones((n_exp, 2304), dtype=np.float32)
    cnt = np.ones((n_exp, 1), dtype=np.float32)
    added[f"blk.{l}.ffn_gate_up_exps.weight.in_sum2"] = gu
    added[f"blk.{l}.ffn_gate_up_exps.weight.counts"] = cnt
    added[f"blk.{l}.ffn_down_exps.weight.in_sum2"] = dn
    added[f"blk.{l}.ffn_down_exps.weight.counts"] = cnt.copy()
    print(f"stage {s}: g^2 mean {float((g**2).mean()):.4f} min {float((g**2).min()):.4g} max {float((g**2).max()):.4g}")
w = gguf.GGUFWriter(out, "imatrix")
w.add_int32("imatrix.version", 2)
for name, v in list(tensors.items()) + list(added.items()):
    w.add_tensor(name, v, raw_shape=v.shape, raw_dtype=gguf.GGMLQuantizationType.F32)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"{out}: {len(tensors)} carried + {len(added)} drafter entries")
