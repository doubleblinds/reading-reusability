"""Replication repair script, v2.3 (run_test16d_v23.py).

Protocol: "Replication test: fresh repair and stronger baselines (sealed protocol)" (Claude Docs, 2 Dec 2026).
Written by Claude Opus 5.5 for Grok to run unchanged. Built from run_test16d.py v2.1 (SHA-256 84b5cbb4...):
the edit, slide, alternate, phases, wrap, same_answer_pairs, inside_gap, score and manifest code is copied
verbatim. What changed for the replication:
  * patients = EVERY included adder whose screening board scored below 90% on held subtraction (no hand-picking);
  * six arms: no edit, fix (alternate 90), uniform 90, random signs 90, same direction 90, noise 90;
  * every arm gets FIVE new boards, board seeds 3001-3005, the same five for every arm and patient; the screening
    board (network seed) is never reused, which guards against regression to the mean;
  * harm check: 10 passing networks drawn with numpy default_rng(20261201), no edit and fix, same five board seeds;
  * also recorded: how many of the 784 addition answers (original addition board) change under each edit;
  * the mechanism check is logged, not a stop condition; no marks are scored here (score_replication.py does that).
v2.3 (after GPT-6's and Grok's red-team reviews, 2 Dec 2026):
  * the no-edit arm is a literal unchanged copy of the adder (v2.2 used a zero-angle FFT round trip, which moves
    some weights by up to 4.4e-16);
  * raw evidence is saved for every board: the edited body once per network and arm, and per board W, c, held
    subtraction predictions and labels, and addition predictions on all 784 cards; each file is written atomically
    and logged with its SHA-256 in an append-only journal.jsonl as soon as the board finishes, so a crash keeps
    everything finished so far. There is no resume: a crash is a logged deviation and the run restarts in a new folder;
  * the environment (platform, Python, NumPy, thread settings) is logged;
  * the screening-board reproduction check is logged and flagged, not a stop: in testing, a 1e-16 weight
    difference moved a failing network's board by 4 held cards (seed 1638: 101 vs 105 of 196).
Board initialisation: train_sub_board seeds numpy default_rng with (board seed + 50021), so board seeds 3001-3005
are RNG seeds 53022-53026.

Usage:
  python run_test16d_v22.py preflight <rep_out_dir>   checks inputs and edit maths; trains nothing
  python run_test16d_v22.py full <rep_out_dir>        trains all boards, writes out_rep16d_full/
<rep_out_dir> is the out_test16b_full folder written by run_test16b_rep.py (adder_*.npz, results.json, log.txt).
run_test16b_rep.py must sit next to this file; its SHA-256 is checked before it is imported.
Needs Python 3 and NumPy only. Refuses to overwrite its output folder.
"""

import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T16B_REP_SHA = "d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4"   # run_test16b_rep.py
BOARD_SEEDS = (3001, 3002, 3003, 3004, 3005)
HARM_N, HARM_DRAW_SEED = 10, 20261201
FIX = 90
ARMS = (("none", "alternate", 0), ("fix", "alternate", FIX), ("uniform", "uniform", FIX),
        ("randsign", "randsign", FIX), ("same", "same", FIX), ("noise", "noise", FIX))
REPRO_CARDS = 3                            # retrained screening boards differing by more than 3 held cards are flagged
RANDOM_SEED_OFFSET = 90001


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_t16b():
    path = HERE / "run_test16b_rep.py"
    if not path.exists() or sha(path) != T16B_REP_SHA:
        print("STOP run_test16b_rep.py missing or hash mismatch"); sys.exit(2)
    spec = importlib.util.spec_from_file_location("run_test16b_rep", path)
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


def all_addition_answers(pack):
    """Argmax answers of the ORIGINAL addition board on all 784 ordered cards."""
    A, B = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    return T.forward(pack, A.ravel(), B.ravel())[0].argmax(1)


def make_arm(adder, name, kind, g, seed):
    """The no-edit arm is a literal copy (v2.3); every other arm is v2.1's edit()."""
    if name == "none":
        return {k: v.copy() for k, v in adder.items()}
    return edit(adder, kind, g, seed)


def save_npz(path, **arrays):
    """Atomic write: temp file, fsync, rename. Returns the file's SHA-256."""
    tmp = path.with_name(path.name + ".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha(path)


def held_predictions(pack, board, held):
    na, nb, ny = T.expand(held, "sub")
    pred = T.forward({**pack, "W": board["W"], "c": board["c"]}, na, nb)[0].argmax(1)
    return pred, ny


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("preflight", "full"):
        print(__doc__); sys.exit(1)
    mode, src = sys.argv[1], Path(sys.argv[2])
    out = HERE / f"out_rep16d_{mode}"
    if out.exists():
        print(f"output folder {out} exists; refusing to overwrite"); sys.exit(1)
    out.mkdir()
    logf = open(out / "log.txt", "w")

    def log(*a):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(line); logf.write(line + "\n"); logf.flush()

    log("Replication repair v2.2", mode, "| script sha256", sha(__file__), "| run_test16b_rep.py sha256",
        sha(HERE / "run_test16b_rep.py"))
    log("numpy", np.__version__, "| python", sys.version.split()[0], "| platform", platform.platform(),
        "| threads", {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
    rpath = src / "results.json"
    res = json.loads(rpath.read_text())
    log("replication results.json sha256", sha(rpath), "| its mode:", res.get("mode"))
    if res.get("mode") != "full":
        T.stop(log, "results.json is not from a full run")
    man = manifest(src)
    sub = res["subtraction_held"]
    included = sorted(int(k) for k in sub)
    patients = sorted(s for s in included if sub[str(s)] < T.PASS_AT)
    passing = sorted(s for s in included if sub[str(s)] >= T.PASS_AT)
    draw = np.random.default_rng(HARM_DRAW_SEED)
    harm = sorted(int(x) for x in draw.choice(passing, size=min(HARM_N, len(passing)), replace=False))
    log(f"included {len(included)} | patients (screening < {T.PASS_AT}) {len(patients)}: {patients}")
    log(f"harm-check networks (draw seed {HARM_DRAW_SEED}): {harm}")
    if len(patients) < 15:
        log("NOTE fewer than 15 patients: marks R1-R5 will be reported as underpowered (protocol rule)")
    seeds = sorted(set(patients) | set(harm))
    adders, splits = {}, {}
    for s in seeds:
        z = np.load(src / f"adder_{s}.npz"); adders[s] = {k: z[k] for k in ("E1", "E2", "b", "W", "c")}
        got = T.content_hash(adders[s])
        if man.get(f"adder_{s}") != got:
            T.stop(log, f"adder_{s} content hash {got} does not match the run's manifest {man.get(f'adder_{s}')}")
        shown, held, _ = T.split_fraction(s, T.FRAC); splits[s] = (shown, held)
    log(f"all {len(seeds)} checkpoints match the manifest (content hashes)")

    # ---- edit maths checks (no training) ----
    for s in seeds:
        A = adders[s]; ps0, pd0, b0 = phases(A["E1"], A["E2"]); pick = alternate(b0)
        Z = edit(A, "alternate", 0, s)
        if not (np.allclose(Z["E1"], A["E1"], atol=1e-10) and np.allclose(Z["E2"], A["E2"], atol=1e-10)):
            T.stop(log, f"zero edit is not the identity for {s}")
        P = edit(A, "alternate", FIX, s); ps, pd, b1 = phases(P["E1"], P["E2"])
        if not np.array_equal(b0, b1) or np.abs(wrap(ps - ps0)).max() > 1e-8 or \
                np.abs(wrap(pd - pd0 - np.where(pick, math.radians(FIX), 0.0))).max() > 1e-8:
            T.stop(log, f"fix slide wrong for {s}")
        P = edit(A, "same", FIX, s); ps, pd, _ = phases(P["E1"], P["E2"])
        if np.abs(wrap(pd - pd0)).max() > 1e-8 or np.abs(wrap(ps - ps0 - np.where(pick, math.radians(FIX), 0))).max() > 1e-8:
            T.stop(log, f"same-direction control wrong for {s}")
    log("edit maths checks passed")

    # ---- mechanism (logged only) ----
    mech = {}
    for s in seeds:
        mech[str(s)] = {name: T.readability(make_arm(adders[s], name, kind, g, s)["E1"],
                                            make_arm(adders[s], name, kind, g, s)["E2"])["readable_count"]
                        for name, kind, g in ARMS}
    log("readable count after each edit:", mech)
    if mode == "preflight":
        log("preflight finished: no boards trained"); return

    # ---- screening reproduction (machine check, patients only) ----
    repro = {}
    for s in patients:
        shown, held = splits[s]; aa, bb, yy = T.expand(shown, "sub")
        B = T.train_sub_board(adders[s], aa, bb, yy, s)
        r = score(adders[s], B, held); want = round(sub[str(s)] * r["sub_n"][1])
        repro[str(s)] = [r["sub_n"][0], want]
    off = {k: v for k, v in repro.items() if abs(v[0] - v[1]) > REPRO_CARDS}
    log("screening-board reproduction (retrained, screening):", repro)
    log(f"reproduction differs by more than {REPRO_CARDS} cards for: {off or 'none'} (logged, not a stop: boards of failing",
        "networks can move several cards from a 1e-16 weight difference or a different machine)")

    # ---- arms x board seeds ----
    results, files = {}, {}
    journal = open(out / "journal.jsonl", "a")

    def record(name, digest):
        files[name] = digest
        journal.write(json.dumps({"file": name, "sha256": digest, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
        journal.flush(); os.fsync(journal.fileno())

    for s in seeds:
        shown, held = splits[s]; aa, bb, yy = T.expand(shown, "sub")
        base_answers = all_addition_answers(adders[s])
        arms = ARMS if s in patients else (ARMS[0], ARMS[1])
        for name, kind, g in arms:
            P = make_arm(adders[s], name, kind, g, s)
            add_answers = all_addition_answers(P)
            changed = int((add_answers != base_answers).sum())
            body = f"body_{name}_{s}.npz"
            record(body, save_npz(out / body, E1=P["E1"], E2=P["E2"], b=P["b"], W_add=P["W"], c_add=P["c"],
                                  add_pred_784=add_answers))
            row = {"group": "patient" if s in patients else "harm", "readable_count": mech[str(s)][name],
                   "inside_gap": inside_gap(P), "addition_answers_changed_784": changed, "boards": {}}
            for bs in BOARD_SEEDS:
                B = T.train_sub_board(P, aa, bb, yy, bs)              # exact board recipe; rng = bs + 50021
                for k in ("E1", "E2", "b"):
                    if not np.array_equal(B[k], P[k]):
                        T.stop(log, f"tables changed during board training {s} {name} {bs}")
                r = score(P, B, held)
                pred, lab = held_predictions(P, B, held)
                bf = f"board_{name}_{s}_{bs}.npz"
                record(bf, save_npz(out / bf, W=B["W"], c=B["c"], held_sub_pred=pred, held_sub_label=lab))
                r["same_answer_pairs"] = same_answer_pairs({**P, "W": B["W"], "c": B["c"]}, held)
                row["boards"][str(bs)] = r
            row["mean_sub"] = float(np.mean([v["sub"] for v in row["boards"].values()]))
            row["add"] = row["boards"][str(BOARD_SEEDS[0])]["add"]           # original addition board: same for every board seed
            results[f"{name}_{s}"] = row
            log(f"{name:9s} {s}: mean sub {row['mean_sub']:.3f} (seeds "
                f"{[round(v['sub'], 3) for v in row['boards'].values()]})  add {row['add']:.3f}  "
                f"addition answers changed {changed}/784  readable {row['readable_count']}")
    (out / "results.json").write_text(json.dumps({
        "script_sha256": sha(__file__), "source_results_sha256": sha(rpath), "board_seeds": BOARD_SEEDS,
        "patients": patients, "harm": harm, "included": included, "screening_repro": repro,
        "mechanism": mech, "results": results, "files": files}, indent=1, default=str))
    log("wrote results.json sha256", sha(out / "results.json"))


if __name__ == "__main__":
    main()
