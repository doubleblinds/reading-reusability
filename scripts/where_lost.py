# Exploratory: is direction lost in the hidden layer (A) or in the answer board (B)?
import sys, json, numpy as np
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
OUT = "/home/claude/r16b/test16b_package/out_test16b_full"
res = json.load(open(OUT + "/results.json"))
seeds = sorted(int(k) for k in res["subtraction_held"])
def ridge(X, Y, lam=1e-3):
    X1 = np.hstack([X, np.ones((len(X), 1))]); G = X1.T @ X1
    return np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), X1.T @ Y)
def ap(X, Wf): return np.hstack([X, np.ones((len(X), 1))]) @ Wf
same_tot = same_dist = 0; rows = []
for s in seeds:
    A = dict(np.load(f"{OUT}/adder_{s}.npz")); B = dict(np.load(f"{OUT}/subboard_{s}.npz"))
    pack = {**A, "W": B["W"], "c": B["c"]}
    shown, held, _ = T.split_fraction(s, T.FRAC)
    H = lambda a, b: (A["E1"][a] + A["E2"][b] + A["b"]) ** 2
    hp = sorted({(min(a, b), max(a, b)) for a, b in held if a != b})
    a = np.array([p[0] for p in hp]); b = np.array([p[1] for p in hp])
    o1 = T.forward(pack, a, b)[0].argmax(1); o2 = T.forward(pack, b, a)[0].argmax(1)
    same = o1 == o2; same_tot += same.sum(); same_dist += (same & (np.abs(o1 - 27) == b - a)).sum()
    # A: how different are the two orders inside? compare to two random different cards
    Hab, Hba = H(a, b), H(b, a); rng = np.random.default_rng(0)
    i, j = rng.integers(0, 28, (2, 2000)); k, l = rng.integers(0, 28, (2, 2000))
    gap_mirror = np.linalg.norm(Hab - Hba, axis=1).mean(); gap_rand = np.linalg.norm(H(i, j) - H(k, l), axis=1).mean()
    # B: can ANY linear board read the order? fit "which is first-bigger" on shown cards, test held mirror pairs
    sa, sb, sy = T.expand(shown, "sub"); m = sa != sb
    Wd = ridge(H(sa[m], sb[m]), np.sign(sa[m] - sb[m])[:, None].astype(float))
    dir_acc = float(((ap(Hab, Wd)[:, 0] < 0).mean() + (ap(Hba, Wd)[:, 0] > 0).mean()) / 2)
    # full fresh subtraction board on the whole hidden layer
    Ws = ridge(H(sa, sb), np.eye(55)[sy]); ha, hb, hy = T.expand(held, "sub")
    refit = float((ap(H(ha, hb), Ws).argmax(1) == hy).mean())
    rows.append(dict(seed=s, sub=res["subtraction_held"][str(s)], same=int(same.sum()), pairs=len(hp),
                     mirror_gap_ratio=float(gap_mirror / gap_rand), direction_probe=dir_acc, fresh_board=refit))
json.dump(rows, open("/home/claude/x1639/where_lost.json", "w"), indent=1)
print(f"same-answer pairs: {same_tot}, of which answer = the correct distance: {same_dist}")
print("seed  sub    same/pairs  inside-gap(mirror/random)  direction-probe  fresh-board")
for r in rows:
    if r["sub"] < 0.9 or r["seed"] in (1639, 1627, 1636):
        print(f"{r['seed']}  {r['sub']:.3f}  {r['same']:3d}/{r['pairs']}      {r['mirror_gap_ratio']:.2f}                     {r['direction_probe']:.3f}            {r['fresh_board']:.3f}")
from scipy.stats import spearmanr
print("gap ratio vs sub rho=%.3f" % spearmanr([r['mirror_gap_ratio'] for r in rows], [r['sub'] for r in rows])[0])
print("probe vs sub rho=%.3f" % spearmanr([r['direction_probe'] for r in rows], [r['sub'] for r in rows])[0])
