# Exploratory (after the results): which part of the hidden layer carries subtraction?
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
OUT = "/home/claude/r16b/test16b_package/out_test16b_full"
res = json.load(open(OUT + "/results.json"))
seeds = [int(k) for k in res["subtraction_held"]]
rows = []
for s in seeds:
    A = dict(np.load(f"{OUT}/adder_{s}.npz")); B = dict(np.load(f"{OUT}/subboard_{s}.npz"))
    shown, held, _ = T.split_fraction(s, T.FRAC)
    E1, E2, bias = A["E1"], A["E2"], A["b"]
    e1, e2 = E1 - E1.mean(0), E2 - E2.mean(0)
    def parts(aa, bb):
        h = E1[aa] + E2[bb] + bias; full = h * h
        cross = 2 * e1[aa] * e2[bb]          # the only part that needs both numbers together
        return full, full - cross, cross     # "solo" part = one number at a time (+ constant)
    def acc(X, W, c, yy): return float(((X @ W + c).argmax(1) == yy).mean())
    ha, hb, hy = T.expand(held, "sub"); sa, sb, sy = T.expand(shown, "sub")
    full, solo, cross = parts(ha, hb)
    r = {"seed": s, "readable": res["readability"][str(s)]["readable_count"],
         "score": res["readability"][str(s)]["readability_score"], "sub": res["subtraction_held"][str(s)],
         "board_full": acc(full, B["W"], B["c"], hy), "board_solo": acc(solo, B["W"], B["c"], hy),
         "board_cross": acc(cross, B["W"], B["c"], hy)}
    # how much of the board's output (signal) comes from each part
    o_solo = solo @ B["W"]; o_cross = cross @ B["W"]
    r["share_solo"] = float(np.var(o_solo - o_solo.mean(1, keepdims=True)) /
                            (np.var(o_solo - o_solo.mean(1, keepdims=True)) + np.var(o_cross - o_cross.mean(1, keepdims=True))))
    rows.append(r)
json.dump(rows, open("/home/claude/x1639/parts.json", "w"), indent=1)
print("seed rd  score  sub   full  solo  cross  solo_share")
for r in sorted(rows, key=lambda r: r["score"]):
    print(f"{r['seed']} {r['readable']}  {r['score']:5.2f}  {r['sub']:.3f} {r['board_full']:.3f} {r['board_solo']:.3f} {r['board_cross']:.3f}  {r['share_solo']:.2f}")
from scipy.stats import spearmanr
print("spearman solo_share vs sub:", spearmanr([r['share_solo'] for r in rows],[r['sub'] for r in rows]))
print("spearman solo_share vs score:", spearmanr([r['share_solo'] for r in rows],[r['score'] for r in rows]))
