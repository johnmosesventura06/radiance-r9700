# make-dspark-conf.py SHARD OUT: the DSpark confidence head of DeepSeek-V4.1-Flash-1017, folded for the host
# model.py DSparkConfidenceHead: conf_logit = proj . cat(x, markov_embed(prev)), proj [1, dim+rank]
# stored bf16, computed in fp32; x = the last stage's hc_pre output (pre-norm), markov_embed = mtp.2.markov_head.embed[prev].
# Out (raw little-endian f32, no header beyond a 16-byte magic+dims):  "DSPKCONF" u32 dim u32 vocab | w_h[dim] | cm[vocab]
# where cm[t] = proj[dim:] . embed[t]  (the markov half of the logit for every predecessor token).
import sys, struct, torch
from safetensors import safe_open
shard, out = sys.argv[1], sys.argv[2]
with safe_open(shard, "pt") as f:
    w = f.get_tensor("mtp.2.confidence_head.proj.weight").float()   # [1, dim+rank]
    e = f.get_tensor("mtp.2.markov_head.embed.weight").float()       # [vocab, rank]
rank = e.shape[1]; dim = w.shape[1] - rank
assert w.shape[0] == 1 and dim > 0, (w.shape, e.shape)
wh = w[0, :dim].contiguous(); wm = w[0, dim:].contiguous()
cm = (e @ wm).contiguous()
with open(out, "wb") as o:
    o.write(b"DSPKCONF" + struct.pack("<II", dim, e.shape[0]))
    o.write(wh.numpy().astype("<f4").tobytes()); o.write(cm.numpy().astype("<f4").tobytes())
print("dim", dim, "rank", rank, "vocab", e.shape[0], "|w_h|", float(wh.norm()), "|w_m|", float(wm.norm()),
      "cm mean/std", float(cm.mean()), float(cm.std()), "->", out)
