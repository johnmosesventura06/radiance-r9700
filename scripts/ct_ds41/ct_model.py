# ct_model.py PREFIX: from the file stager per-layer CSVs of both ranks (RADIANCE_FILE_TIMING_LAYERS),
# fit experts_us ~ units (card, host, file) and project the CPU tail: host units leave the card and run on
# the CPU from the layer start (ct_post sits ahead of the trigger), shared over both ranks at BW GB/s.
import csv, sys, collections
import numpy as np
pre = sys.argv[1]
rows = {}
for r in (0, 1):
    for d in csv.DictReader(open(f"{pre}.rank{r}.csv")):
        rows[(int(d["pass"]), int(d["layer"]), r)] = d
keys = sorted({(p, l) for (p, l, r) in rows if (p, l, 0) in rows and (p, l, 1) in rows})
A, y = [], []
for (p, l) in keys:
    for r in (0, 1):
        d = rows[(p, l, r)]
        A.append([1, int(d["units_card"]), int(d["units_host"]), int(d["units_file"])]); y.append(float(d["experts_us"]))
coef, *_ = np.linalg.lstsq(np.array(A, float), np.array(y), rcond=None)
print("experts_us = %.1f + %.1f card + %.1f host + %.1f file (per unit, us)" % tuple(coef))
ub = 13.55e6
for bw in (25e9, 45e9, 50e9):
  for share in (0, 1):
    cur = new = 0.0; passes = collections.defaultdict(lambda: [0.0, 0.0])
    for (p, l) in keys:
        X, Xn, H = [], [], []
        for r in (0, 1):
            d = rows[(p, l, r)]
            g, e = float(d["gap_us"]), float(d["experts_us"])
            h = int(d["units_host"])
            X.append(g + e); H.append(h)
            Xn.append(g + max(0.0, e - coef[2] * h))
        cpu = [(H[0] + H[1]) * ub / bw * 1e6 + 20 if share else H[r] * ub / (bw / 2) * 1e6 + 20 for r in (0, 1)]
        Tn = max(max(Xn[r], cpu[r] if H[r] or (share and sum(H)) else 0) for r in (0, 1))
        passes[p][0] += max(X); passes[p][1] += Tn
    c = np.mean([v[0] for v in passes.values()]) / 1e3; n = np.mean([v[1] for v in passes.values()]) / 1e3
    print("CPU %.0f GB/s socket, share=%d: max(gap+experts) summed over layers %.1f ms/pass now -> %.1f ms (-%.1f ms)" % (bw / 1e9, share, c, n, c - n))
hs = [int(rows[(p, l, r)]["units_host"]) for (p, l) in keys for r in (0, 1)]
print("host units a layer a rank: mean %.2f, layers with 0: %.0f%%, passes %d, layers/pass %d" % (np.mean(hs), 100 * np.mean(np.array(hs) == 0), len({p for p, l in keys}), len(keys) // max(1, len({p for p, l in keys}))))
