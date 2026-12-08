"""Test 16d: repairing direction by hand.

Protocol: "Test 16d: repairing direction by hand" (Claude Docs, 18 Nov 2026).
Written by Claude Opus 5.5 for Grok to run unchanged.

Version 2.1 (after GPT-6's and Grok's red-team reviews, 18 Nov 2026). v2.1 only demotes the 180-degree mark to
exploratory: the hidden layer is NOT order-symmetric at 180 degrees (the bias term breaks it), so there was no
sound reason to predict failure there.

Question: Test 16b's failing adders lose the ORDER of the two numbers (9-4 and 4-9 give the same hidden pattern),
because in each neuron the two number tables carry the same wave with a phase gap of 0 or 180 degrees. Sliding the
two tables' main waves in OPPOSITE directions keeps the sum wave (what addition reads) and changes only the gap.
GPT-6 showed that sliding EVERY neuron by the same amount cannot help: all gaps move together and the frozen
readability measure is unchanged. The fix therefore slides only every other neuron within each frequency group, so
the neurons of one frequency end up with two different gaps (0 and 90 degrees). Does that make subtraction learnable
with the exact Test 16b board recipe, while the original addition board still works?

Usage:
  python run_test16d.py preflight <test16b_out_dir>   checks inputs and the edit maths; trains nothing, scores nothing
  python run_test16d.py full <test16b_out_dir>        runs everything, scores once, writes out_test16d_full/
<test16b_out_dir> is Grok's out_test16b_full folder (adder_*.npz, subboard_*.npz, results.json).
run_test16b.py v3 must sit next to this file; its SHA-256 is checked before it is imported.
Needs Python 3 and NumPy only. Refuses to overwrite its output folder.
"""

import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T16B_SHA = "b8133f927c08ec23d3c432167a243b7c14b5148278d0fe6692069ea3f0d72c73"
RESULTS_16B_SHA = "7da232771b5ad624f98a0c05174793836312168b05de4fef177caa7c0e0d0ca4"   # Grok's Test 16b results.json
PATIENTS = (1602, 1605, 1607, 1631, 1638)  # rule: readable count 0 and subtraction < 0.60 in Test 16b
TOP5 = (1636, 1622, 1610, 1644, 1642)      # 5 highest readability scores in Test 16b ("do no harm", secondary)
DOSES = (0, 45, 90, 135, 180)              # change in the picked neurons' phase gap, degrees; 90 is the fix
FIX = 90
ADD_LOSS_MAX = 0.05                        # F2: no patient may lose more than 5 points of held addition
REPRO_CARDS = 3                            # no-edit board must match Test 16b within 3 held cards
RANDOM_SEED_OFFSET = 90001


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_t16b():
    path = HERE / "run_test16b.py"
    if not path.exists() or sha(path) != T16B_SHA:
        print("STOP run_test16b.py missing or not v3 (hash mismatch)"); sys.exit(2)
    spec = importlib.util.spec_from_file_location("run_test16b", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


T = load_t16b()


# ---------------- the edit -------------------------------------------------------------------------------------
def main_bins(E1, E2):
    """Each neuron's main frequency, chosen exactly as the frozen readability measure chooses it."""
    e1 = E1 - E1.mean(0); e2 = E2 - E2.mean(0)
    F1 = np.fft.rfft(e1, axis=0)[1:14]; F2 = np.fft.rfft(e2, axis=0)[1:14]
    return (np.abs(F1) * np.abs(F2)).argmax(0) + 1          # rfft bin index (1..13)


def slide(E, bins, angles):
    """Rotate each neuron's main-frequency component by its angle (radians); everything else untouched."""
    m = E.mean(0); F = np.fft.rfft(E - m, axis=0)
    u = np.arange(E.shape[1])
    F[bins, u] = F[bins, u] * np.exp(1j * angles)
    return np.fft.irfft(F, n=E.shape[0], axis=0) + m


def alternate(bins):
    """Every other neuron within each main-frequency group (by neuron index): fixed by the weights alone."""
    pick = np.zeros(128, bool)
    for f in np.unique(bins):
        u = np.where(bins == f)[0]; pick[u[::2]] = True
    return pick


def edit(adder, kind, gap_deg, seed):
    """kind:
    'alternate' - THE FIX: picked neurons E1 +g/2, E2 -g/2 (sum kept, their gap moves by g); others untouched
    'uniform'   - every neuron E1 +g/2, E2 -g/2 (v1's proposal; GPT-6: cannot change readability)
    'same'      - picked neurons E1 +g/2, E2 +g/2 (gap kept, sum moves by g)
    'randsign'  - picked neurons, same bins and same 45-degree size per table, random independent signs
    'noise'     - Gaussian noise on both tables, scaled to the size of the fix's change"""
    E1, E2 = adder["E1"], adder["E2"]; bins = main_bins(E1, E2); pick = alternate(bins)
    h = math.radians(gap_deg) / 2
    a1 = np.zeros(128); a2 = np.zeros(128)
    if kind == "alternate":
        a1[pick], a2[pick] = h, -h
    elif kind == "uniform":
        a1[:], a2[:] = h, -h
    elif kind == "same":
        a1[pick], a2[pick] = h, h
    elif kind == "randsign":
        rng = np.random.default_rng(seed + RANDOM_SEED_OFFSET)
        a1[pick] = h * rng.choice([-1, 1], pick.sum()); a2[pick] = h * rng.choice([-1, 1], pick.sum())
    elif kind == "noise":
        F = edit(adder, "alternate", gap_deg, seed)
        rng = np.random.default_rng(seed + RANDOM_SEED_OFFSET + 1)
        d1 = rng.normal(size=E1.shape); d2 = rng.normal(size=E2.shape)
        N1 = E1 + d1 * np.linalg.norm(F["E1"] - E1) / np.linalg.norm(d1)
        N2 = E2 + d2 * np.linalg.norm(F["E2"] - E2) / np.linalg.norm(d2)
        return {"E1": N1, "E2": N2, "b": adder["b"].copy(), "W": adder["W"].copy(), "c": adder["c"].copy()}
    else:
        raise ValueError(kind)
    return {"E1": slide(E1, bins, a1), "E2": slide(E2, bins, a2), "b": adder["b"].copy(),
            "W": adder["W"].copy(), "c": adder["c"].copy()}


def edited_share(E1, E2):
    """Average share of each neuron's wave power that sits in its main bin (how much of it the edit touches)."""
    bins = main_bins(E1, E2); u = np.arange(128); out = []
    for E in (E1, E2):
        P = np.abs(np.fft.rfft(E - E.mean(0), axis=0)) ** 2
        out.append(P[bins, u] / (P[1:].sum(0) + 1e-12))
    return float(np.mean(out))


def phases(E1, E2):
    bins = main_bins(E1, E2); u = np.arange(128)
    F1 = np.fft.rfft(E1 - E1.mean(0), axis=0)[bins, u]; F2 = np.fft.rfft(E2 - E2.mean(0), axis=0)[bins, u]
    return np.angle(F1) + np.angle(F2), np.angle(F1) - np.angle(F2), bins


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


# ---------------- measurements -----------------------------------------------------------------------------------
def same_answer_pairs(pack, held):
    hp = sorted({(min(a, b), max(a, b)) for a, b in held if a != b})
    a = np.array([p[0] for p in hp]); b = np.array([p[1] for p in hp])
    o1 = T.forward(pack, a, b)[0].argmax(1); o2 = T.forward(pack, b, a)[0].argmax(1)
    return int((o1 == o2).sum()), len(hp)


def inside_gap(pack):
    H = lambda a, b: (pack["E1"][a] + pack["E2"][b] + pack["b"]) ** 2
    A, B = np.meshgrid(np.arange(28), np.arange(28), indexing="ij"); a, b = A.ravel(), B.ravel(); m = a < b
    rng = np.random.default_rng(0); i, j, k, l = rng.integers(0, 28, (4, 2000))
    return float(np.linalg.norm(H(a[m], b[m]) - H(b[m], a[m]), axis=1).mean() /
                 np.linalg.norm(H(i, j) - H(k, l), axis=1).mean())


def score(pack, board, held):
    na, nb, ny = T.expand(held, "sub"); r_s, n_s = T.right({**pack, "W": board["W"], "c": board["c"]}, na, nb, ny)
    ha, hb, hy = T.expand(held, "add"); r_a, n_a = T.right(pack, ha, hb, hy)        # pack carries the ORIGINAL addition board
    return {"sub": r_s / n_s, "sub_n": [r_s, n_s], "add": r_a / n_a, "add_n": [r_a, n_a]}


# ---------------- main -------------------------------------------------------------------------------------------
def manifest(src):
    """Content hashes Grok's Test 16b run recorded for every saved network (log.txt, 'saved networks' list)."""
    out = {}
    for line in (src / "log.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-2].startswith("adder_") and len(parts[-1]) == 16:
            out[parts[-2]] = parts[-1]
    return out


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("preflight", "full"):
        print(__doc__); sys.exit(1)
    mode, src = sys.argv[1], Path(sys.argv[2])
    out = HERE / f"out_test16d_{mode}"
    if out.exists():
        print(f"output folder {out} exists; refusing to overwrite"); sys.exit(1)
    out.mkdir()
    logf = open(out / "log.txt", "w")

    def log(*a):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(line); logf.write(line + "\n"); logf.flush()

    log("Test 16d v2.1", mode, "| script sha256", sha(__file__), "| run_test16b.py sha256", sha(HERE / "run_test16b.py"))
    log("numpy", np.__version__, "| python", sys.version.split()[0])
    # ---- source integrity: Grok's Test 16b results and every checkpoint used ----
    if sha(src / "results.json") != RESULTS_16B_SHA:
        T.stop(log, "Test 16b results.json does not match its recorded hash")
    log("Test 16b results.json sha256 matches", RESULTS_16B_SHA)
    res16b = json.loads((src / "results.json").read_text()); man = manifest(src)
    rule = sorted(int(k) for k, v in res16b["readability"].items()
                  if v["readable_count"] == 0 and res16b["subtraction_held"][k] < 0.60)
    if tuple(rule) != PATIENTS:
        T.stop(log, f"patient rule gives {rule}, protocol says {list(PATIENTS)}")
    top = sorted(res16b["readability"], key=lambda k: -res16b["readability"][k]["readability_score"])[:5]
    if sorted(int(x) for x in top) != sorted(TOP5):
        T.stop(log, f"top-5 rule gives {top}, protocol says {TOP5}")
    failing = sorted(int(k) for k, v in res16b["subtraction_held"].items() if v < T.PASS_AT)
    log("patients:", PATIENTS, "| all Test 16b failures (secondary):", failing, "| top 5 (secondary):", TOP5)
    seeds = sorted(set(PATIENTS) | set(failing) | set(TOP5))
    adders, splits = {}, {}
    for s in seeds:
        z = np.load(src / f"adder_{s}.npz"); adders[s] = {k: z[k] for k in ("E1", "E2", "b", "W", "c")}
        got = T.content_hash(adders[s])
        if man.get(f"adder_{s}") != got:
            T.stop(log, f"adder_{s} content hash {got} does not match Test 16b manifest {man.get(f'adder_{s}')}")
        shown, held, _ = T.split_fraction(s, T.FRAC); splits[s] = (shown, held)
    log(f"all {len(seeds)} checkpoints match the Test 16b manifest (content hashes)")

    # ---- edit maths checks (no training, no scores) ----
    for s in seeds:
        A = adders[s]; ps0, pd0, b0 = phases(A["E1"], A["E2"]); pick = alternate(b0)
        Z = edit(A, "alternate", 0, s)
        if not (np.allclose(Z["E1"], A["E1"], atol=1e-10) and np.allclose(Z["E2"], A["E2"], atol=1e-10)):
            T.stop(log, f"zero edit is not the identity for {s}")
        for g in DOSES:
            P = edit(A, "alternate", g, s); ps, pd, b1 = phases(P["E1"], P["E2"])
            want = np.where(pick, math.radians(g), 0.0)
            if not np.array_equal(b0, b1) or np.abs(wrap(ps - ps0)).max() > 1e-8 or np.abs(wrap(pd - pd0 - want)).max() > 1e-8:
                T.stop(log, f"alternate slide wrong for {s} at {g}")
        P = edit(A, "same", FIX, s); ps, pd, _ = phases(P["E1"], P["E2"])
        if np.abs(wrap(pd - pd0)).max() > 1e-8 or np.abs(wrap(ps - ps0 - np.where(pick, math.radians(FIX), 0))).max() > 1e-8:
            T.stop(log, f"same-direction control wrong for {s}")
    log("edit maths checks passed: zero edit = identity; the fix keeps every sum phase and moves the picked",
        "neurons' gap by exactly the dose; same-direction keeps every gap; main frequencies unchanged")

    # ---- mechanism check on the frozen weights, BEFORE any board is trained (GPT-6) ----
    mech = {}
    for s in PATIENTS:
        A = adders[s]; row = {"edited_share": edited_share(A["E1"], A["E2"]),
                              "strong_units": T.readability(A["E1"], A["E2"])["strong_units"]}
        for name, kind, g in [("none", "alternate", 0), ("uniform90", "uniform", 90)] + \
                             [(f"alternate{d}", "alternate", d) for d in DOSES[1:]]:
            P = edit(A, kind, g, s); r = T.readability(P["E1"], P["E2"])
            row[name] = [r["readable_count"], round(r["readability_score"], 4)]
        mech[s] = row
        log(f"mechanism {s}: readable count, score ->", {k: v for k, v in row.items()})
    if not all(mech[s]["alternate90"][0] >= 1 for s in PATIENTS):
        T.stop(log, "the fix does not raise the frozen readability measure on every patient")
    log("mechanism check passed: the fix gives every patient readable frequencies (weights only, no training)")
    if mode == "preflight":
        log("preflight finished: no boards trained, no scores"); return

    # ---- full run ----
    arms = [("alternate", d) for d in DOSES] + [("uniform", FIX), ("same", FIX), ("randsign", FIX), ("noise", FIX)]
    results, saved = {}, {}
    for s in seeds:
        shown, held = splits[s]; aa, bb, yy = T.expand(shown, "sub")
        todo = arms if s in PATIENTS else [("alternate", 0), ("alternate", FIX)]
        for kind, g in todo:
            P = edit(adders[s], kind, g, s)
            B = T.train_sub_board(P, aa, bb, yy, s)                     # exact Test 16b recipe, tables frozen
            for k in ("E1", "E2", "b"):
                if not np.array_equal(B[k], P[k]):
                    T.stop(log, f"tables changed during board training {s} {kind} {g}")
            name = f"{kind}{g}_{s}"
            np.savez(out / f"{name}.npz", E1=P["E1"], E2=P["E2"], board_W=B["W"], board_c=B["c"])
            saved[name] = sha(out / f"{name}.npz")
            r = score(P, B, held); r["same_answer_pairs"] = same_answer_pairs({**P, "W": B["W"], "c": B["c"]}, held)
            r["inside_gap"] = inside_gap(P); r["readable_count"] = T.readability(P["E1"], P["E2"])["readable_count"]
            results[name] = r
        got = results[f"alternate0_{s}"]["sub_n"][0]
        want = round(res16b["subtraction_held"][str(s)] * results[f"alternate0_{s}"]["sub_n"][1])
        log(f"seed {s}: no-edit board {got} vs Test 16b {want} held cards")
        if abs(got - want) > REPRO_CARDS:
            T.stop(log, f"no-edit board does not reproduce Test 16b for {s}")
    orig_add = {s: results[f"alternate0_{s}"]["add"] for s in seeds}
    for name in sorted(results):
        r = results[name]; s = int(name.split("_")[1])
        log(f"{name:16s} sub {r['sub']:.3f}  add {r['add']:.3f} (change {r['add'] - orig_add[s]:+.3f})  same-answer "
            f"{r['same_answer_pairs'][0]}/{r['same_answer_pairs'][1]}  inside-gap {r['inside_gap']:.2f}  readable {r['readable_count']}")

    # ---- marks (patients only) ----
    g = lambda kind, d, key: [results[f"{kind}{d}_{s}"][key] for s in PATIENTS]
    fix_sub, fix_add = g("alternate", FIX, "sub"), g("alternate", FIX, "add")
    joint = lambda kind, d: sum(results[f"{kind}{d}_{s}"]["sub"] >= T.PASS_AT and
                                results[f"{kind}{d}_{s}"]["add"] >= T.INCLUDE_AT for s in PATIENTS)
    m = {}
    m["F1"] = joint("alternate", FIX) >= 4
    m["F2"] = all(orig_add[s] - results[f"alternate{FIX}_{s}"]["add"] <= ADD_LOSS_MAX for s in PATIENTS)
    ctrl = {"no_edit": np.mean(g("alternate", 0, "sub")), "uniform": np.mean(g("uniform", FIX, "sub")),
            "same": np.mean(g("same", FIX, "sub")), "noise": np.mean(g("noise", FIX, "sub"))}
    m["F3"] = all(np.mean(fix_sub) - v >= 0.20 for v in ctrl.values())
    m["F4"] = joint("alternate", FIX) > joint("randsign", FIX)
    explore_180 = float(np.mean(g("alternate", 180, "sub")))      # v2.1: exploratory only, not a mark (see protocol)
    before = sum(results[f"alternate0_{s}"]["same_answer_pairs"][0] for s in PATIENTS)
    after = sum(results[f"alternate{FIX}_{s}"]["same_answer_pairs"][0] for s in PATIENTS)
    m["F6"] = after <= 0.25 * before
    log("patients, fix subtraction:", [round(v, 3) for v in fix_sub], "| fix addition:", [round(v, 3) for v in fix_add],
        "| addition change:", [round(results[f"alternate{FIX}_{s}"]["add"] - orig_add[s], 3) for s in PATIENTS])
    log("patients, joint successes (sub >= 0.90 and add >= 0.95): fix", joint("alternate", FIX),
        "| random signs", joint("randsign", FIX))
    log("patients, mean subtraction by dose:", {d: round(float(np.mean(g("alternate", d, "sub"))), 3) for d in DOSES})
    log("controls, mean subtraction:", {k: round(float(v), 3) for k, v in ctrl.items()},
        "| random signs", round(float(np.mean(g("randsign", FIX, "sub"))), 3), "| fix", round(float(np.mean(fix_sub)), 3))
    log(f"same-answer pairs, patients: before {before}, after fix {after}")
    log(f"exploratory (no mark): 180-degree dose mean subtraction {explore_180:.3f}")
    for k in sorted(m):
        log(f"{k}: {'PASS' if m[k] else 'FAIL'}")
    sec = {grp: {str(s): {"before": results[f"alternate0_{s}"]["sub"], "after": results[f"alternate{FIX}_{s}"]["sub"],
                          "add_before": orig_add[s], "add_after": results[f"alternate{FIX}_{s}"]["add"]} for s in ss}
           for grp, ss in (("all_16b_failures", failing), ("top5", TOP5))}
    for grp in sec:
        log(f"secondary, {grp}: mean subtraction before", round(float(np.mean([v["before"] for v in sec[grp].values()])), 3),
            "after", round(float(np.mean([v["after"] for v in sec[grp].values()])), 3))
    (out / "results.json").write_text(json.dumps({"marks": m, "exploratory_180_mean_sub": explore_180, "mechanism": {str(k): v for k, v in mech.items()},
                                                  "results": results, "secondary": sec, "controls": ctrl,
                                                  "saved": saved}, indent=1, default=str))
    log("saved files:", len(saved)); log("wrote results.json")


if __name__ == "__main__":
    main()
