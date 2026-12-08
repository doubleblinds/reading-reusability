"""score_replication.py v2 - scores every mark of the replication protocol (2 Dec 2026) from RAW saved evidence.

v2 (after GPT-6's and Grok's red-team reviews): NumPy only (exact signed-rank test written here, no SciPy); every
input is authenticated before any mark is computed; every number is recomputed from the saved arrays rather than
read from JSON summaries; undefined cases are reported as NOT EVALUABLE instead of being forced to pass or fail.

v3.1 (after GPT-6's v4 review): also checks predictions.json's hash against log.txt, the order seal < predictions <
boards finished, at least MIN_INCLUDED (24) included adders, finite adder and screening-board weights, the sealed
adder hashes and strong-neuron counts in measures.json.
v3 (after GPT-6's v3 review): the screening run is re-derived too. The full population (seeds 2001-2096), inclusion
(addition >= 0.95), readability, and every screening subtraction score are recomputed from the saved adders and
screening boards; the measures must have been sealed (log.txt) before predictions.json and any board; P1 is NOT
EVALUABLE if its Spearman is undefined.

Usage:
  python3 score_replication.py <rep16b_out_dir> <rep16d_out_dir> <out_scores.json>
    rep16b_out_dir : out_test16b_full written by run_sealed_16b.py (results.json, predictions.json, measures.json,
                     log.txt, adder_*.npz, subboard_*.npz)
    rep16d_out_dir : out_rep16d_full written by run_test16d_v23.py full
run_test16b_rep.py, measures_v2.py, run_sealed_16b.py and run_test16d_v23.py must sit next to this file (hash-checked before import).

What is checked before scoring (any failure stops the script with a message; nothing is scored):
  * script hashes of all three upstream scripts, as recorded inside their outputs and as files on disk;
  * the Test 16b-style run is a full run; included networks, predictions.json and results.json agree;
  * every adder's content hash matches the run's own manifest (log.txt);
  * measures.json equals a fresh recomputation from those adders (to 1e-12) and every value is finite;
  * the repair run names this exact screening results file (SHA-256), the exact patients (every included network
    below 0.90, recomputed here), the exact harm draw (recomputed), board seeds 3001-3005, and exactly the expected
    arms, with no missing and no extra entries;
  * every saved body and board file exists and matches the SHA-256 in results.json and journal.jsonl;
  * every edited body equals a fresh recomputation of that arm's edit from the authenticated adder;
  * every saved board's held predictions equal a fresh forward pass, held labels equal the split's labels, and every
    score (subtraction, addition, same-answer pairs) is recomputed from those arrays.

Marks (protocol wording in the Claude Doc). Each is PASS, FAIL or NOT EVALUABLE:
  R1  >= 80% of patients: mean subtraction (5 board seeds) >= 0.90 AND addition (original board) >= 0.95, under the fix
  R2  mean per-patient gain over no edit (matched seeds, averaged) >= 0.20 AND exact two-sided signed-rank p < 0.01
  R3  fix beats same direction AND noise by >= 0.20 each (means over patients of per-patient seed means)
  R4  no patient loses more than 0.05 of held addition under the fix
  R5  same-answer mirror pairs, pooled over patients and board seeds, drop >= 75% under the fix
      (NOT EVALUABLE if the pooled no-edit count is 0)
  P1  Spearman(readability score from predictions.json, screening subtraction) >= 0.50
  P2  paired bootstrap 95% interval of rho(readability) - rho(tables-alike, less alike = better) lies above 0
  P3  the same for rho(readability) - rho(inside gap)
  P4  balanced accuracy of the readable-count rule >= 0.75 (NOT EVALUABLE if all networks pass or all fail)
  R1-R5 are NOT EVALUABLE with zero patients; with fewer than 15 they are scored and flagged underpowered.
Extra (not a mark): combined rank = mean of readability rank and inside-gap rank (rank 1 = best, ties averaged).
Bootstrap: 20,000 resamples over whole networks, numpy default_rng(20261203); resamples where a Spearman is
undefined (a constant vector) are dropped and counted. Spearman uses average ranks for ties.
Exact signed-rank: zero differences dropped (Wilcoxon), average ranks for tied |differences|, exact distribution of
the positive-rank sum under random signs, two-sided p = min(1, 2 * smaller tail).
"""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIN = {"run_test16b_rep.py": "d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4",
       "measures_v2.py": "68875aeadc269a4e8f47916700d4e7900f13242f7808461af5feec60a677e472",
       "run_sealed_16b.py": "03e3d7027d9f1553a00f1d48f379a2cbced429bf385516bcd91e0b01d9207b5d",
       "run_test16d_v23.py": "9ee8fbabc3e79b9b70c321a6248c635baa35b950520db421e30c4e4a1d433638"}
BOARD_SEEDS = (3001, 3002, 3003, 3004, 3005)
HARM_N, HARM_DRAW_SEED = 10, 20261201
ARM_NAMES = ("none", "fix", "uniform", "randsign", "same", "noise")
PASS_AT, INCLUDE_AT = 0.90, 0.95
BOOT_N, BOOT_SEED = 20000, 20261203
UNDERPOWERED_BELOW = 15


class Stop(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Stop(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name):
    path = HERE / name
    need(path.exists(), f"{name} missing next to the scorer")
    need(sha(path) == PIN[name], f"{name} SHA-256 {sha(path)} does not match pinned {PIN[name]}")
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    argv = sys.argv; sys.argv = [str(path)]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


# ---------------- statistics (NumPy only) ----------------
def avg_ranks_1d(x):
    x = np.asarray(x, float)
    need(np.all(np.isfinite(x)), "non-finite value reached a ranking")
    order = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    vals, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        sums = np.bincount(inv, weights=r); r = (sums / counts)[inv]
    return r


def avg_ranks(X):
    X = np.asarray(X, float)
    return avg_ranks_1d(X) if X.ndim == 1 else np.vstack([avg_ranks_1d(row) for row in X])


def spearman(x, y):
    rx, ry = avg_ranks(x), avg_ranks(y)
    rx = rx - rx.mean(-1, keepdims=True); ry = ry - ry.mean(-1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (rx * ry).sum(-1) / np.where(den > 0, den, 1), np.nan)


def interval(d):
    d = np.asarray(d, float); ok = np.isfinite(d)
    if ok.sum() == 0:
        return None, 0
    return [float(np.percentile(d[ok], 2.5)), float(np.percentile(d[ok], 97.5))], int(ok.sum())


def signed_rank_exact(diffs):
    """Exact two-sided Wilcoxon signed-rank p-value (zeros dropped, ties averaged), via the exact
    distribution of the positive-rank sum when each nonzero difference's sign is equally likely +/-."""
    d = np.asarray(diffs, float); d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0, 0
    r2 = np.rint(2 * avg_ranks_1d(np.abs(d))).astype(int)       # doubled ranks are integers even with ties
    w = int(r2[d > 0].sum()); total = int(r2.sum())
    dist = np.zeros(total + 1); dist[0] = 1.0
    for v in r2:
        dist[v:] = dist[v:] + dist[:total + 1 - v].copy()
    dist = dist / dist.sum()
    lower = float(dist[:w + 1].sum()); upper = float(dist[w:].sum())
    return min(1.0, 2 * min(lower, upper)), n


def signed_rank_dp_check():
    """Self-test: DP against brute-force enumeration on small cases."""
    rng = np.random.default_rng(5)
    for n in (1, 2, 5, 8):
        for _ in range(5):
            d = rng.integers(-3, 4, n).astype(float)
            p, m = signed_rank_exact(d)
            dd = d[d != 0]
            if len(dd) == 0:
                continue
            r2 = np.rint(2 * avg_ranks_1d(np.abs(dd))).astype(int); w = r2[dd > 0].sum()
            sums = [sum(r2[i] for i in range(len(dd)) if (k >> i) & 1) for k in range(2 ** len(dd))]
            lo = np.mean([s <= w for s in sums]); hi = np.mean([s >= w for s in sums])
            need(abs(p - min(1, 2 * min(lo, hi))) < 1e-12, "signed-rank self-test failed")


# ---------------- main ----------------
def main():
    if len(sys.argv) != 4:
        print(__doc__); sys.exit(1)
    d16b, d16d, pout = map(Path, sys.argv[1:])
    pmeas = d16b / "measures.json"
    T = load("run_test16b_rep.py"); M = load("measures_v2.py"); D = load("run_test16d_v23.py")
    signed_rank_dp_check()
    me = sha(__file__)
    print(f"score_replication.py v2 SHA-256 {me} | numpy {np.__version__}")

    # ---- screening run: every number re-derived from the saved arrays (GPT-6 review B2) ----
    p16 = d16b / "results.json"; r16 = json.loads(p16.read_text())
    preds = json.loads((d16b / "predictions.json").read_text())
    need(r16.get("mode") == "full", "screening results.json is not from a full run")
    need(r16.get("script") == PIN["run_test16b_rep.py"], "screening results.json was not written by run_test16b_rep.py")
    man = {}
    for line in (d16b / "log.txt").read_text().splitlines():   # the run's own 'saved networks' list (adders and boards)
        parts = line.split()
        if len(parts) >= 2 and parts[-2].startswith(("adder_", "subboard_")) and len(parts[-1]) == 16:
            man[parts[-2]] = parts[-1]
    population = list(T.ADDER_SEEDS)
    need(population == list(range(2001, 2097)), "run_test16b_rep.py's seed list is not 2001-2096")
    adders, splits, add_acc = {}, {}, {}
    for s in population:
        f = d16b / f"adder_{s}.npz"
        need(f.exists(), f"adder_{s}.npz missing: the full population of 96 must be present")
        z = np.load(f); A = {k: z[k] for k in ("E1", "E2", "b", "W", "c")}
        need(all(np.all(np.isfinite(v)) for v in A.values()), f"adder_{s} has non-finite weights")
        h = T.content_hash(A)
        need(man.get(f"adder_{s}") == h and r16.get("weights", {}).get(f"adder_{s}") == h,
             f"adder_{s} content hash does not match the run's manifest and results.json")
        adders[s] = A; shown, held, _ = T.split_fraction(s, T.FRAC); splits[s] = (shown, held)
        ha, hb, hy = T.expand(held, "add"); r_, n_ = T.right(A, ha, hb, hy); add_acc[s] = r_ / n_
    included = [s for s in population if add_acc[s] >= T.INCLUDE_AT]
    need(len(included) >= T.MIN_INCLUDED, f"only {len(included)} adders qualify; the runner requires {T.MIN_INCLUDED}")
    need([int(x) for x in r16["seeds"]] == included, "results.json's included list differs from inclusion recomputed from the weights")
    need(sorted(int(k) for k in r16["subtraction_held"]) == included, "subtraction scores do not cover exactly the included networks")
    need(sorted(int(k) for k in preds) == included, "predictions.json does not cover exactly the included networks")
    sub = {}
    for s in included:
        need(abs(r16["addition_held"][str(s)] - add_acc[s]) < 1e-12, f"addition score for {s} differs from recomputation")
        rd_ = T.readability(adders[s]["E1"], adders[s]["E2"])
        pr = preds[str(s)]; rr = r16["readability"][str(s)]
        need(pr["readable_count"] == rd_["readable_count"] == rr["readable_count"] and
             abs(pr["readability_score"] - rd_["readability_score"]) < 1e-12 and
             pr["readability_score"] == rr["readability_score"],
             f"readability for {s} differs from recomputation from the weights")   # 1e-12: SVD rounding differs across machines (seen: 8.9e-16)
        need(pr["predict_pass"] == (rd_["readable_count"] >= 1) and math.isfinite(rd_["readability_score"]),
             f"predict_pass or readability inconsistent for {s}")
        fb = d16b / f"subboard_{s}.npz"
        need(fb.exists(), f"screening board subboard_{s}.npz missing")
        zb = np.load(fb); Bd = {"W": zb["W"], "c": zb["c"]}
        need(np.all(np.isfinite(Bd["W"])) and np.all(np.isfinite(Bd["c"])), f"subboard_{s} has non-finite weights")
        need(man.get(f"subboard_{s}") == T.content_hash(Bd) and r16["weights"].get(f"subboard_{s}") == T.content_hash(Bd),
             f"subboard_{s} content hash does not match the run's manifest")
        sa, sb, sy = T.expand(splits[s][1], "sub"); r_, n_ = T.right({**adders[s], **Bd}, sa, sb, sy)
        need(abs(r16["subtraction_held"][str(s)] - r_ / n_) < 1e-12, f"screening score for {s} differs from its saved board")
        sub[s] = r_ / n_
    lines = (d16b / "log.txt").read_text().splitlines()
    seal_i = [i for i, l in enumerate(lines) if l.startswith("measures sealed before any subtraction board:")]
    pred_i = [i for i, l in enumerate(lines) if l.startswith("predictions written before any subtraction board:")]
    board_i = [i for i, l in enumerate(lines) if l.startswith("tables unchanged by frozen board training:")]
    need(len(seal_i) == 1 and len(pred_i) == 1 and len(board_i) == 1 and seal_i[0] < pred_i[0] < board_i[0],
         "log.txt does not show, once each and in this order: measures sealed, predictions written, boards finished")
    need(lines[seal_i[0]].split()[7] == sha(pmeas), "measures.json differs from the file sealed in log.txt")
    need(lines[pred_i[0]].split()[-1] == sha(d16b / "predictions.json"), "predictions.json differs from the file sealed in log.txt")

    # ---- measures ----
    mj = json.loads(pmeas.read_text())
    need(mj.get("script_sha256") == PIN["measures_v2.py"], "measures.json was not written by measures_v2.py")
    meas = mj["measures"]
    need(mj.get("wrapper_sha256") == PIN["run_sealed_16b.py"], "measures.json was not sealed by run_sealed_16b.py")
    need(sorted(int(k) for k in meas) == population, "measures.json does not cover exactly the 96 adders")
    for s in population:
        m_ = meas[str(s)]
        need(m_.get("adder_file_sha256") == sha(d16b / f"adder_{s}.npz") and m_.get("adder_content_hash") == T.content_hash(adders[s]),
             f"measures.json's sealed adder hashes for {s} do not match the adder file")
        need(m_.get("strong_units") == int(T.readability(adders[s]["E1"], adders[s]["E2"])["strong_units"]),
             f"measures.json's strong-neuron count for {s} differs from recomputation")
    for s in included:
        need(str(s) in meas, f"measures.json lacks {s}")
        ta, ig = M.tables_alike(adders[s]), M.inside_gap(adders[s], s)
        need(math.isfinite(ta) and math.isfinite(ig), f"non-finite measure for {s}")
        need(abs(ta - meas[str(s)]["tables_alike"]) < 1e-12 and abs(ig - meas[str(s)]["inside_gap"]) < 1e-12,
             f"measures.json differs from recomputation for {s}")

    # ---- repair run: identity of everything ----
    p16d = d16d / "results.json"; rd = json.loads(p16d.read_text())
    need(rd.get("script_sha256") == PIN["run_test16d_v23.py"], "repair results.json was not written by run_test16d_v23.py")
    need(rd.get("source_results_sha256") == sha(p16), "repair run used a different screening results.json")
    need(tuple(rd.get("board_seeds", ())) == BOARD_SEEDS, "board seeds are not 3001-3005")
    patients = sorted(s for s in included if sub[s] < PASS_AT)
    passing = sorted(s for s in included if sub[s] >= PASS_AT)
    harm = sorted(int(x) for x in np.random.default_rng(HARM_DRAW_SEED).choice(passing, size=min(HARM_N, len(passing)), replace=False)) if passing else []
    need([int(s) for s in rd["patients"]] == patients, "repair run's patient list differs from the rule's")
    need([int(s) for s in rd["harm"]] == harm, "repair run's harm draw differs from the fixed draw")
    need(sorted(int(s) for s in rd["included"]) == sorted(included), "repair run's included list differs")
    want = {f"{a}_{s}" for s in patients for a in ARM_NAMES} | {f"{a}_{s}" for s in harm for a in ("none", "fix")}
    need(set(rd["results"]) == want, f"repair entries differ from expected: missing {sorted(want - set(rd['results']))[:5]}, "
                                     f"extra {sorted(set(rd['results']) - want)[:5]}")
    journal = {}
    for line in (d16d / "journal.jsonl").read_text().splitlines():
        e = json.loads(line); need(e["file"] not in journal, f"journal lists {e['file']} twice"); journal[e["file"]] = e["sha256"]
    need(journal == rd["files"], "journal.jsonl and results.json file lists differ")

    # ---- recompute every number from raw arrays ----
    kinds = {a: (k, g) for a, k, g in D.ARMS}
    val = {}                                                     # (arm, s) -> dict of recomputed values
    for key in sorted(want):
        arm, s = key.split("_"); s = int(s); shown, held = splits[s]
        body_f = f"body_{arm}_{s}.npz"
        need(body_f in journal and sha(d16d / body_f) == journal[body_f], f"{body_f} missing or hash mismatch")
        z = np.load(d16d / body_f)
        P = D.make_arm(adders[s], arm, *kinds[arm], s)
        for k_saved, k in (("E1", "E1"), ("E2", "E2"), ("b", "b"), ("W_add", "W"), ("c_add", "c")):
            need(np.array_equal(z[k_saved], P[k]), f"{body_f}: saved {k_saved} differs from a fresh recomputation of the edit")
        ha, hb, hy = T.expand(held, "add"); r_a, n_a = T.right(P, ha, hb, hy)
        A_, B_ = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
        need(np.array_equal(z["add_pred_784"], T.forward(P, A_.ravel(), B_.ravel())[0].argmax(1)), f"{body_f}: addition predictions differ")
        base = T.forward(adders[s], A_.ravel(), B_.ravel())[0].argmax(1)
        na, nb, ny = T.expand(held, "sub")
        hp = sorted({(min(a, b), max(a, b)) for a, b in held if a != b})
        pa = np.array([q[0] for q in hp]); pb = np.array([q[1] for q in hp])
        subs, mirrors = [], []
        for bs in BOARD_SEEDS:
            bf = f"board_{arm}_{s}_{bs}.npz"
            need(bf in journal and sha(d16d / bf) == journal[bf], f"{bf} missing or hash mismatch")
            zb = np.load(d16d / bf); Q = {**P, "W": zb["W"], "c": zb["c"]}
            need(np.all(np.isfinite(zb["W"])) and np.all(np.isfinite(zb["c"])), f"{bf}: non-finite board")
            pred = T.forward(Q, na, nb)[0].argmax(1)
            need(np.array_equal(pred, zb["held_sub_pred"]), f"{bf}: saved predictions differ from a fresh forward pass")
            need(np.array_equal(ny, zb["held_sub_label"]), f"{bf}: saved labels differ from the split's labels")
            subs.append(float((pred == ny).mean()))
            o1 = T.forward(Q, pa, pb)[0].argmax(1); o2 = T.forward(Q, pb, pa)[0].argmax(1)
            mirrors.append(int((o1 == o2).sum()))
            jr = rd["results"][key]["boards"][str(bs)]
            need(abs(jr["sub"] - subs[-1]) < 1e-12 and jr["same_answer_pairs"][0] == mirrors[-1], f"{bf}: results.json summary differs from raw arrays")
        val[(arm, s)] = {"subs": subs, "mean_sub": float(np.mean(subs)), "add": r_a / n_a, "mirrors": mirrors,
                         "changed_784": int((z["add_pred_784"] != base).sum())}
    print(f"authenticated: {len(included)} networks, {len(patients)} patients, {len(harm)} harm-check networks, "
          f"{len(journal)} saved files; every score recomputed from raw arrays")

    # ---------------- P marks ----------------
    seeds = included; n = len(seeds)
    y = np.array([sub[s] for s in seeds])
    read = np.array([preds[str(s)]["readability_score"] for s in seeds])
    count = np.array([preds[str(s)]["readable_count"] for s in seeds])
    alike = -np.array([meas[str(s)]["tables_alike"] for s in seeds])
    gap = np.array([meas[str(s)]["inside_gap"] for s in seeds])
    comb = lambda R_, G_: -(avg_ranks(-R_) + avg_ranks(-G_)) / 2
    rho = {"readability": float(spearman(read, y)), "tables_alike": float(spearman(alike, y)),
           "inside_gap": float(spearman(gap, y)), "combined_rank": float(spearman(comb(read, gap), y))}
    idx = np.random.default_rng(BOOT_SEED).integers(0, n, (BOOT_N, n))
    Y, R, A, G = y[idx], read[idx], alike[idx], gap[idx]
    sR, sA, sG = spearman(R, Y), spearman(A, Y), spearman(G, Y); sC = spearman(comb(R, G), Y)
    ci2, k2 = interval(sR - sA); ci3, k3 = interval(sR - sG)
    extra = {nm: interval(sC - sx) for nm, sx in (("readability", sR), ("inside_gap", sG), ("tables_alike", sA))}
    passed = y >= PASS_AT; called = count >= 1
    out = {}
    out["P1"] = "NOT EVALUABLE" if not math.isfinite(rho["readability"]) else ("PASS" if rho["readability"] >= 0.50 else "FAIL")
    out["P2"] = "NOT EVALUABLE" if ci2 is None else ("PASS" if ci2[0] > 0 else "FAIL")
    out["P3"] = "NOT EVALUABLE" if ci3 is None else ("PASS" if ci3[0] > 0 else "FAIL")
    if passed.all() or (~passed).all():
        out["P4"] = "NOT EVALUABLE"; bal = None
    else:
        bal = float(((called & passed).sum() / passed.sum() + (~called & ~passed).sum() / (~passed).sum()) / 2)
        out["P4"] = "PASS" if bal >= 0.75 else "FAIL"

    # ---------------- R marks ----------------
    detail_r = {}
    if not patients:
        for k in ("R1", "R2", "R3", "R4", "R5"):
            out[k] = "NOT EVALUABLE"
    else:
        sm = lambda arm, s: val[(arm, s)]["mean_sub"]
        gain = np.array([np.mean(np.array(val[("fix", s)]["subs"]) - np.array(val[("none", s)]["subs"])) for s in patients])
        arm_mean = {a: float(np.mean([sm(a, s) for s in patients])) for a in ARM_NAMES}
        joint = int(sum(sm("fix", s) >= PASS_AT and val[("fix", s)]["add"] >= INCLUDE_AT for s in patients))
        p_sr, n_sr = signed_rank_exact(gain)
        loss = np.array([val[("none", s)]["add"] - val[("fix", s)]["add"] for s in patients])
        mir = {a: int(sum(sum(val[(a, s)]["mirrors"]) for s in patients)) for a in ("none", "fix")}
        out["R1"] = "PASS" if joint >= 0.80 * len(patients) else "FAIL"
        out["R2"] = "PASS" if gain.mean() >= 0.20 and p_sr < 0.01 else "FAIL"
        out["R3"] = "PASS" if (arm_mean["fix"] - arm_mean["same"] >= 0.20 and arm_mean["fix"] - arm_mean["noise"] >= 0.20) else "FAIL"
        out["R4"] = "PASS" if np.all(loss <= 0.05 + 1e-12) else "FAIL"
        out["R5"] = "NOT EVALUABLE" if mir["none"] == 0 else ("PASS" if mir["fix"] <= 0.25 * mir["none"] else "FAIL")
        detail_r = {"R1_joint": joint, "R2_mean_gain": float(gain.mean()), "R2_exact_signed_rank_p": p_sr,
                    "R2_nonzero_gains": n_sr, "R2_per_patient_gain": {str(s): float(g) for s, g in zip(patients, gain)},
                    "arm_means": arm_mean, "R4_worst_addition_loss": float(loss.max()), "R5_pooled_mirror_pairs": mir,
                    "no_edit_patients_passing_on_fresh_boards": int(sum(sm("none", s) >= PASS_AT for s in patients)),
                    "per_patient_seed_scores": {f"{a}_{s}": val[(a, s)]["subs"] for s in patients for a in ARM_NAMES}}
    harm_rows = {str(s): {"sub_none": val[("none", s)]["mean_sub"], "sub_fix": val[("fix", s)]["mean_sub"],
                          "add_none": val[("none", s)]["add"], "add_fix": val[("fix", s)]["add"],
                          "addition_answers_changed_784": val[("fix", s)]["changed_784"]} for s in harm}
    detail = {"n_included": n, "n_failed": int((~passed).sum()), "n_patients": len(patients),
              "underpowered": 0 < len(patients) < UNDERPOWERED_BELOW, "spearman": rho,
              "P2_interval": ci2, "P2_valid_resamples": k2, "P3_interval": ci3, "P3_valid_resamples": k3,
              "balanced_accuracy": bal, "calls_right": int((called == passed).sum()),
              "extra_combined_minus_each": {k: {"interval": v[0], "valid_resamples": v[1]} for k, v in extra.items()},
              **detail_r, "harm_check": harm_rows,
              "harm_below_95_addition": int(sum(v["add_fix"] < INCLUDE_AT for v in harm_rows.values()))}
    for k in ("R1", "R2", "R3", "R4", "R5", "P1", "P2", "P3", "P4"):
        print(f"{k}: {out[k]}")
    print(json.dumps(detail, indent=1))
    pout.write_text(json.dumps({"script_sha256": me, "inputs": {"screening_results": sha(p16), "measures": sha(pmeas),
                                "repair_results": sha(p16d)}, "marks": out, "detail": detail}, indent=1))
    print(f"wrote {pout} SHA-256 {sha(pout)}")


if __name__ == "__main__":
    try:
        main()
    except Stop as e:
        print(f"STOP {e}\nNothing was scored."); sys.exit(2)
