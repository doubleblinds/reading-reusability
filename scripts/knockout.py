# Exploratory: knock out unit groups in the TRAINED board (no refitting) and see which answers break
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
OUT = "/home/claude/r16b/test16b_package/out_test16b_full"
for s in [1639, 1607, 1605, 1627, 1636]:
    A = dict(np.load(f"{OUT}/adder_{s}.npz")); B = dict(np.load(f"{OUT}/subboard_{s}.npz"))
    shown, held, _ = T.split_fraction(s, T.FRAC); ha, hb, hy = T.expand(held, "sub")
    e1 = A["E1"] - A["E1"].mean(0); e2 = A["E2"] - A["E2"].mean(0)
    F1 = np.fft.rfft(e1, axis=0)[1:14]; F2 = np.fft.rfft(e2, axis=0)[1:14]
    cr = np.abs(F1) * np.abs(F2); k = cr.argmax(0); strong = cr[k, np.arange(128)] / (cr.sum(0)+1e-12) >= .5
    h = A["E1"][ha] + A["E2"][hb] + A["b"]; H = h*h; base = H.mean(0)   # knocked-out units held at their average
    def run(keep):
        X = np.where(keep, H, base); p = (X @ B["W"] + B["c"]).argmax(1)
        wrong = p != hy; mirror = (p == (hb - ha + 27)) & wrong   # answered b-a instead of a-b
        return (p == hy).mean(), wrong.sum(), mirror.sum()
    for name, keep in [("all", np.ones(128, bool)), ("strong only", strong), ("weak only", ~strong)]:
        a, w, m = run(keep); print(f"{s} {name:12s} right {a:.3f}  wrong {w:3d}  of which mirror (b-a) {m}")
    print()
