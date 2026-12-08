# Exploratory: backwards-reading vs lost-direction, using both orders of each held pair
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
OUT = "/home/claude/r16b/test16b_package/out_test16b_full"
res = json.load(open(OUT + "/results.json"))
seeds = sorted(int(k) for k in res["subtraction_held"])
print("seed  sub    pairs bothRight sameAnswer(lost) bothReversed(backwards) other")
tot = np.zeros(4, int)
for s in seeds:
    A = dict(np.load(f"{OUT}/adder_{s}.npz")); B = dict(np.load(f"{OUT}/subboard_{s}.npz"))
    pack = {**A, "W": B["W"], "c": B["c"]}
    _, held, _ = T.split_fraction(s, T.FRAC)
    P = [(a, b) for a, b in held if a != b]
    P = sorted({(min(a, b), max(a, b)) for a, b in P})
    a = np.array([p[0] for p in P]); b = np.array([p[1] for p in P])
    o1 = T.forward(pack, a, b)[0].argmax(1) - 27; o2 = T.forward(pack, b, a)[0].argmax(1) - 27
    right = (o1 == a - b) & (o2 == b - a)
    same = (o1 == o2) & (np.abs(o1) == np.abs(a - b))
    back = (o1 == b - a) & (o2 == a - b)
    c = np.array([right.sum(), same.sum(), back.sum(), len(P) - right.sum() - same.sum() - back.sum()]); tot += c
    if res["subtraction_held"][str(s)] < 0.9 or s in (1639, 1627, 1636):
        print(f"{s}  {res['subtraction_held'][str(s)]:.3f}  {len(P):3d}   {c[0]:3d}       {c[1]:3d}              {c[2]:3d}                   {c[3]}")
print("all 46 seeds:", dict(zip(["both right", "same answer", "both reversed", "other"], tot.tolist())))
