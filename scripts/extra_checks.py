# Exploratory checks after the cold-pass review (not preregistered). Prints its own hash.
# (1) saved 16b subtraction boards rescored on their own training (shown) cards
# (2) 4 extra board starts per network (seed + 1000..4000), same split and 16b recipe
# (3) simple "two tables alike" measure vs readability: Spearman with held subtraction, paired bootstrap
# Usage: python3 extra_checks.py <dir with run_test16b.py> <16b out dir> <output json>
import sys, json, hashlib
import numpy as np
from scipy.stats import spearmanr

print("extra_checks.py sha256", hashlib.sha256(open(__file__, "rb").read()).hexdigest())
SRC, OUT, DEST = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, SRC); import run_test16b as T
res = json.load(open(OUT + "/results.json"))
seeds = sorted(int(k) for k in res["subtraction_held"])
pred = {s: res["predict_pass"][str(s)] for s in seeds}
rows = []
for s in seeds:
    A = dict(np.load(f"{OUT}/adder_{s}.npz")); B = np.load(f"{OUT}/subboard_{s}.npz")
    shown, held, _ = T.split_fraction(s, T.FRAC)
    sa, sb, sy = T.expand(shown, "sub"); ha, hb, hy = T.expand(held, "sub")
    P = {"E1": A["E1"], "E2": A["E2"], "b": A["b"], "W": B["W"], "c": B["c"]}
    tr, trn = T.right(P, sa, sb, sy); he, hen = T.right(P, ha, hb, hy)
    extra = []
    for off in (1000, 2000, 3000, 4000):
        Q = T.train_sub_board(A, sa, sb, sy, s + off)
        extra.append(T.right(Q, ha, hb, hy)[0] / hen)
    e1 = A["E1"] - A["E1"].mean(0); e2 = A["E2"] - A["E2"].mean(0)
    r = (e1 * e2).sum(0) / (np.linalg.norm(e1, axis=0) * np.linalg.norm(e2, axis=0) + 1e-12)
    rows.append({"seed": s, "predict_pass": pred[s], "held": he / hen, "held_recorded": res["subtraction_held"][str(s)],
                 "train": tr / trn, "extra_held": extra, "mean_abs_match": float(np.mean(np.abs(r))),
                 "readability": res["readability"][str(s)]["readability_score"]})
    print(s, f"train {tr}/{trn}  held {he}/{hen}  extra", [round(x, 3) for x in extra], flush=True)

held = np.array([r["held"] for r in rows]); rd = np.array([r["readability"] for r in rows])
mm = np.array([r["mean_abs_match"] for r in rows]); pp = np.array([r["predict_pass"] for r in rows])
summ = {}
for i, off in enumerate((1000, 2000, 3000, 4000)):
    h = np.array([r["extra_held"][i] for r in rows]); real = h >= 0.90
    acc = int((real == pp).sum()); tpr = (pp & real).sum() / real.sum(); tnr = (~pp & ~real).sum() / (~real).sum()
    summ[f"seed+{off}"] = {"called_right": acc, "balanced": float((tpr + tnr) / 2), "spearman": float(spearmanr(rd, h)[0]),
                           "passes": int(real.sum()), "gap_points": float(100 * (h[pp].mean() - h[~pp].mean()))}
avg = np.mean([[r["held"]] + r["extra_held"] for r in rows], axis=1)
summ["spearman_vs_5board_mean"] = float(spearmanr(rd, avg)[0])
spread = np.ptp([[r["held"]] + r["extra_held"] for r in rows], axis=1) * 100
summ["spread_points_median"] = float(np.median(spread)); summ["spread_points_max"] = float(spread.max())
rho_m = spearmanr(-mm, held)[0]; rho_r = spearmanr(rd, held)[0]
rng = np.random.default_rng(20261121); d = []
for _ in range(20000):
    i = rng.integers(0, len(rows), len(rows))
    d.append(spearmanr(rd[i], held[i])[0] - spearmanr(-mm[i], held[i])[0])
summ["tables_alike_rho"] = float(rho_m); summ["readability_rho"] = float(rho_r)
summ["diff_ci95"] = [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
tr = np.array([r["train"] for r in rows])
summ["train_acc_failures"] = {r["seed"]: round(r["train"], 3) for r in rows if r["held"] < 0.90}
summ["train_acc_passes_range"] = [float(tr[held >= 0.90].min()), float(tr[held >= 0.90].max())]
print(json.dumps(summ, indent=1))
json.dump({"rows": rows, "summary": summ}, open(DEST, "w"), indent=1)
