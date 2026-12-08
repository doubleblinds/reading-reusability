# Exploratory: where inside the "together" part does subtraction live?
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
OUT = "/home/claude/r16b/test16b_package/out_test16b_full"
res = json.load(open(OUT + "/results.json"))
seeds = [int(k) for k in res["subtraction_held"]]

def keep_freqs(E, mask_f):         # mask_f: (15,128) which rfft bins to keep per unit
    F = np.fft.rfft(E - E.mean(0), axis=0)
    return np.fft.irfft(F * mask_f, n=28, axis=0)

def fit_test(Xs, ys, Xh, yh, lam=1e-3):
    Xs1 = np.hstack([Xs, np.ones((len(Xs), 1))]); Xh1 = np.hstack([Xh, np.ones((len(Xh), 1))])
    Y = np.eye(55)[ys]; G = Xs1.T @ Xs1
    Wf = np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), Xs1.T @ Y)
    return float(((Xh1 @ Wf).argmax(1) == yh).mean())

rows = []
for s in seeds:
    A = dict(np.load(f"{OUT}/adder_{s}.npz"))
    shown, held, _ = T.split_fraction(s, T.FRAC)
    sa, sb, sy = T.expand(shown, "sub"); ha, hb, hy = T.expand(held, "sub")
    e1 = A["E1"] - A["E1"].mean(0); e2 = A["E2"] - A["E2"].mean(0)
    F1 = np.fft.rfft(e1, axis=0)[1:14]; F2 = np.fft.rfft(e2, axis=0)[1:14]
    cross = np.abs(F1) * np.abs(F2); k = cross.argmax(0)
    strong = cross[k, np.arange(128)] / (cross.sum(0) + 1e-12) >= 0.5
    dom = np.zeros((15, 128)); dom[k + 1, np.arange(128)] = 1        # dominant bin per unit
    def X(a, b, E1, E2, units): return (2 * E1[a] * E2[b])[:, units]
    allu = np.arange(128); su = np.where(strong)[0]; wu = np.where(~strong)[0]
    d1, d2 = keep_freqs(e1, dom), keep_freqs(e2, dom)               # clean single waves
    r1, r2 = e1 - d1, e2 - d2                                       # everything the clean wave misses
    test = lambda E1, E2, u: fit_test(X(sa, sb, E1, E2, u), sy, X(ha, hb, E1, E2, u), hy) if len(u) else 0.0
    rows.append({"seed": s, "sub": res["subtraction_held"][str(s)],
                 "score": res["readability"][str(s)]["readability_score"], "n_strong": int(strong.sum()),
                 "all_together": test(e1, e2, allu),
                 "strong_clean_waves": test(d1, d2, su),
                 "strong_full": test(e1, e2, su),
                 "weak_units": test(e1, e2, wu),
                 "leftover_only": test(r1, r2, allu)})
json.dump(rows, open("/home/claude/x1639/ablate.json", "w"), indent=1)
keys = ["all_together", "strong_clean_waves", "strong_full", "weak_units", "leftover_only"]
print("seed  score  sub   nS  " + "  ".join(k[:12] for k in keys))
for r in sorted(rows, key=lambda r: r["score"]):
    print(f"{r['seed']} {r['score']:5.2f} {r['sub']:.3f} {r['n_strong']:3d}  " + "  ".join(f"{r[k]:.3f}       " for k in keys))
from scipy.stats import spearmanr
for k in keys: print(k, "vs sub: rho=%.3f" % spearmanr([r[k] for r in rows], [r["sub"] for r in rows])[0])
