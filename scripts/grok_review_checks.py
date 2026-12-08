# Exploratory checks requested in Grok's manuscript review (19 Nov 2026). Reads saved checkpoints only.
import sys, json, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/home/claude/t16b"); import run_test16b as T
sys.argv = ['x']; sys.path.insert(0, "/home/claude/t16d"); import run_test16d as D
O16 = "/home/claude/r16b/test16b_package/out_test16b_full"
res = json.load(open(O16 + "/results.json")); seeds = sorted(int(k) for k in res["subtraction_held"])
sub = {s: res["subtraction_held"][str(s)] for s in seeds}
# (2) robustness of the 0.76 "everything except main wave" ranking without seed 1639
ab = {r["seed"]: r for r in json.load(open("ablate.json"))}
for key in ("leftover_only", "strong_clean_waves"):
    a = [ab[s][key] for s in seeds]; b = [sub[s] for s in seeds]
    a2 = [ab[s][key] for s in seeds if s != 1639]; b2 = [sub[s] for s in seeds if s != 1639]
    print(f"(2) {key}: rho all 46 = {spearmanr(a, b)[0]:.3f}, without 1639 = {spearmanr(a2, b2)[0]:.3f}")
# (3) inside-gap with a shuffled-row control (E2 rows shuffled, as C1 did for readability)
def gap(E1, E2, bias):
    H = lambda a, b: (E1[a] + E2[b] + bias) ** 2
    A, B = np.meshgrid(np.arange(28), np.arange(28), indexing="ij"); a, b = A.ravel(), B.ravel(); m = a < b
    rng = np.random.default_rng(0); i, j, k, l = rng.integers(0, 28, (4, 2000))
    return np.linalg.norm(H(a[m], b[m]) - H(b[m], a[m]), axis=1).mean() / np.linalg.norm(H(i, j) - H(k, l), axis=1).mean()
real, shuf = [], []
for s in seeds:
    z = np.load(f"{O16}/adder_{s}.npz")
    real.append(gap(z["E1"], z["E2"], z["b"]))
    perm = np.random.default_rng(77 + s).permutation(28)
    shuf.append(gap(z["E1"], z["E2"][perm], z["b"]))
b = [sub[s] for s in seeds]
print(f"(3) inside gap rho real = {spearmanr(real, b)[0]:.3f}; E2 rows shuffled = {spearmanr(shuf, b)[0]:.3f}; shuffled gaps range {min(shuf):.2f}-{max(shuf):.2f}")
# (4) retrained ADDITION board on the edited (fix) tables, exact Test 16b board recipe, 5 patients
O16D = "/home/claude/r16d/all16/test16d_v21/out_test16d_full"
for s in D.PATIENTS:
    z = np.load(f"{O16}/adder_{s}.npz"); A = {k: z[k] for k in z.files}
    e = np.load(f"{O16D}/alternate90_{s}.npz"); P = {"E1": e["E1"], "E2": e["E2"], "b": A["b"]}
    shown, held, _ = T.split_fraction(s, T.FRAC); aa, bb, yy = T.expand(shown, "add"); ha, hb, hy = T.expand(held, "add")
    Bn = T.train_sub_board(P, aa, bb, yy, s)
    new = T.right(Bn, ha, hb, hy); old = T.right({**P, "W": A["W"], "c": A["c"]}, ha, hb, hy)
    orig = T.right(A, ha, hb, hy)
    print(f"(4) {s}: addition original net {orig[0]}/{orig[1]}, edited + original board {old[0]}/{old[1]}, edited + retrained board {new[0]}/{new[1]}")
