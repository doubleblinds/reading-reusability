"""one_off_checks.py - saved script for the figures the paper (Appendix A) lists as computed in one-off checks.

Reproduces, from the saved files only (nothing here changes a result or trains an adder):
  (1) bootstrap 95% intervals over whole networks (20,000 resamples, seed 20261120): Spearman and balanced accuracy
  (2) Wilson 95% interval for the pass/fail accuracy (36 of 46)
  (3) exact paired test of the rule against always-pass
  (4) the 364/387 split of the 751 same-answer pairs by the sign of the repeated answer
  (5) seed 1639's switch-off with knocked-out neurons held at their TRAINING-card average
  (6) retrained addition boards on the fix-edited tables of seeds 1642 and 1644
  (7) C4: Spearman of the all-card least-squares accuracy with held subtraction accuracy (0.80)

Requires Python 3 and NumPy. Edit the three path constants below. Usage: python one_off_checks.py
"""
import json, sys, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_test16b as T                       # unchanged; main() does not run on import

O16 = ROOT / "data" / "test16b_out"           # prospective-test adders and screening boards
O16D = ROOT / "data" / "test16d_out"          # repair-experiment saved networks
RES = ROOT / "results" / "test16b_results.json"


def ranks(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def balanced(call, ok):
    call, ok = np.asarray(call, bool), np.asarray(ok, bool)
    if ok.all() or (~ok).all():
        return float("nan")
    return float(((call & ok).sum() / ok.sum() + (~call & ~ok).sum() / (~ok).sum()) / 2)


res = json.loads(RES.read_text())
seeds = [int(s) for s in res["subtraction_held"]]
score = np.array([res["readability"][str(s)]["readability_score"] for s in seeds])
sub = np.array([res["subtraction_held"][str(s)] for s in seeds])
call = np.array([bool(res["predict_pass"][str(s)]) for s in seeds])
ok = sub >= T.PASS_AT
out = {"n_networks": len(seeds)}

# (1) bootstrap over whole networks
rng = np.random.default_rng(20261120); rho, ba = [], []
for _ in range(20000):
    i = rng.integers(0, len(seeds), len(seeds))
    rho.append(spearman(score[i], sub[i])); ba.append(balanced(call[i], ok[i]))
rho, ba = np.array(rho), np.array(ba)
out["bootstrap_spearman_95"] = [float(np.nanpercentile(rho, 2.5)), float(np.nanpercentile(rho, 97.5))]
out["bootstrap_balanced_accuracy_95"] = [float(np.nanpercentile(ba, 2.5)), float(np.nanpercentile(ba, 97.5))]
out["bootstrap_valid"] = [int(np.isfinite(rho).sum()), int(np.isfinite(ba).sum())]

# (2) Wilson interval for accuracy
k, n, z = int((call == ok).sum()), len(seeds), 1.959963984540054
c = (k + z * z / 2) / (n + z * z); h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
out["accuracy"] = [k, n]; out["wilson_95"] = [c - h, c + h]

# (3) exact paired (sign) test: rule against always-pass, on the networks where they disagree
rule_only = int(((call == ok) & ~ok).sum())          # rule right, always-pass wrong
pass_only = int(((call != ok) & ok).sum())           # always-pass right, rule wrong
m, lo = rule_only + pass_only, min(rule_only, pass_only)
p = min(1.0, 2 * sum(math.comb(m, j) for j in range(lo + 1)) / 2 ** m)
out["paired_test"] = {"rule_right_always_pass_wrong": rule_only, "always_pass_right_rule_wrong": pass_only, "p_two_sided": p}

# (4) same-answer pairs and the sign of the repeated answer (held pairs, both orders, trained board)
same = pos = neg = 0
for s in seeds:
    A = dict(np.load(O16 / f"adder_{s}.npz")); B = dict(np.load(O16 / f"subboard_{s}.npz"))
    _, held, _ = T.split_fraction(s, T.FRAC)
    for a, b in held:
        if a == b:
            continue
        p1 = int(T.forward({**A, **B}, np.array([a]), np.array([b]))[0].argmax(1)[0]) - 27
        p2 = int(T.forward({**A, **B}, np.array([b]), np.array([a]))[0].argmax(1)[0]) - 27
        if p1 == p2:
            same += 1; pos += p1 > 0; neg += p1 < 0
out["same_answer_pairs"] = {"total": same, "positive": pos, "negative": neg}

# (5) seed 1639 switch-off, knocked-out neurons held at their training-card average
s = 1639
A = dict(np.load(O16 / f"adder_{s}.npz")); B = dict(np.load(O16 / f"subboard_{s}.npz"))
shown, held, _ = T.split_fraction(s, T.FRAC)
ha, hb, hy = T.expand(held, "sub"); ta, tb, _ = T.expand(shown, "sub")
e1 = A["E1"] - A["E1"].mean(0); e2 = A["E2"] - A["E2"].mean(0)
F1 = np.fft.rfft(e1, axis=0)[1:14]; F2 = np.fft.rfft(e2, axis=0)[1:14]
cr = np.abs(F1) * np.abs(F2); kk = cr.argmax(0); strong = cr[kk, np.arange(128)] / (cr.sum(0) + 1e-12) >= .5
H = (A["E1"][ha] + A["E2"][hb] + A["b"]) ** 2
base = ((A["E1"][ta] + A["E2"][tb] + A["b"]) ** 2).mean(0)
ko = {}
for name, keep in [("single_frequency_only", strong), ("mixed_frequency_only", ~strong)]:
    pr = (np.where(keep, H, base) @ B["W"] + B["c"]).argmax(1)
    ko[name] = [int((pr == hy).sum()), int(len(hy))]
out["seed_1639_training_average_knockout"] = ko

# (6) retrained addition boards on the fix-edited (alternate90) tables, exact board recipe
rb = {}
for s in (1642, 1644):
    A = dict(np.load(O16 / f"adder_{s}.npz")); e = np.load(O16D / f"alternate90_{s}.npz")
    P = {"E1": e["E1"], "E2": e["E2"], "b": A["b"]}
    shown, held, _ = T.split_fraction(s, T.FRAC); aa, bb, yy = T.expand(shown, "add"); ha, hb, hy = T.expand(held, "add")
    Bn = T.train_sub_board(P, aa, bb, yy, s)
    rb[str(s)] = {"original": list(map(int, T.right(A, ha, hb, hy))),
                  "edited_original_board": list(map(int, T.right({**P, "W": A["W"], "c": A["c"]}, ha, hb, hy))),
                  "edited_retrained_board": list(map(int, T.right(Bn, ha, hb, hy)))}
out["retrained_addition_boards"] = rb

# (7) C4 against held subtraction accuracy
lsq = np.array([res["least_squares_all_cards"][str(s)] for s in seeds])
out["c4_spearman_lsq_vs_held_subtraction"] = spearman(lsq, sub)
out["c4_spearman_lsq_vs_readability"] = spearman(lsq, score)

print(json.dumps(out, indent=1))
(HERE / "one_off_checks.json").write_text(json.dumps(out, indent=1))
