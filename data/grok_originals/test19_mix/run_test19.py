"""Test 19. Best of both. Five arms on the eight finished Test 7 adders.

FROZEN and OPEN match Test 16. MIX-16 and MIX-4 keep those tables frozen
and train extra units. PRACTICE trains like OPEN and also practises adding.
ADD never trains. The loss for PRACTICE is the subtracting mean-squared
error plus the adding mean-squared error, each with weight 1.
"""

import hashlib
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PREC = HERE.parent
sys.path.insert(0, str(PREC / "test6"))
sys.path.insert(0, str(PREC / "test16_frozen"))
import run_test6 as t6
import run_test16 as t16

T6 = PREC / "test6"
T7 = PREC / "test7"
T16 = PREC / "test16_frozen"
LOG = HERE / "session.txt"
SEEDS = list(range(401, 409))
SNAPS = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 350, 500]
SNAPS += list(range(750, 3001, 250))
assert SNAPS == t16.SNAPS
ARMS = ("FROZEN", "OPEN", "MIX-16", "MIX-4", "PRACTICE")


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def checksum(arr):
    raw = np.ascontiguousarray(arr).tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def pairs_of(arr):
    return [tuple(int(x) for x in row) for row in arr]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Fraction):
        return str(o)
    raise TypeError(type(o))


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, default=conv))


def answers(E1, E2, b, W, c, aa, bb):
    hidden = E1[aa] + E2[bb] + b
    out = (hidden * hidden) @ W + c
    return out.argmax(1)


def first_at(rows, bar):
    for row in rows:
        if row["new"][0] / row["new"][1] >= bar:
            return row["step"]
    return None


def load_expect():
    saved = json.loads((T16 / "results.json").read_text())
    out = {}
    for seed_row in saved["seeds"]:
        out[seed_row["seed"]] = {
            "FROZEN": seed_row["FROZEN"]["rows"],
            "OPEN": seed_row["OPEN"]["rows"],
        }
    return out


def compare_c1(kind, seed, rows, expect_rows):
    bad = []
    if len(rows) != len(expect_rows):
        return [f"C1 {kind} {seed} length {len(rows)} != {len(expect_rows)}"]
    for got, want in zip(rows, expect_rows):
        if got["step"] != want["step"]:
            bad.append(f"C1 {kind} {seed} step {got['step']} != {want['step']}")
            break
        for key in ("shown", "new"):
            if got[key] != want[key]:
                bad.append(
                    f"C1 {kind} {seed} step {got['step']} {key} {got[key]} != {want[key]}"
                )
                break
        if bad:
            break
        if kind == "OPEN" and got["add"] != want["add"]:
            bad.append(
                f"C1 OPEN {seed} step {got['step']} add {got['add']} != {want['add']}"
            )
            break
    return bad


def new_blocks(seed, E1, E2):
    rng = np.random.default_rng(seed + 60013)
    E1n = rng.normal(0.0, rms(E1), size=(28, 16))
    E2n = rng.normal(0.0, rms(E2), size=(28, 16))
    # Stated shape is 55 x 16 (classes by new units), same pattern as 28 x 16.
    board = rng.normal(0.0, 1.0 / math.sqrt(128), size=(55, 16))
    Wn = np.ascontiguousarray(board.T)
    bn = np.zeros(16, dtype=np.float64)
    return E1n, E2n, Wn, bn


def train_base(kind, E1, E2, b, W, c, W_add, c_add, sub_train, sub_held, add_held, grid):
    aa, bb, yy = sub_train
    na, nb, ny = sub_held
    ha, hb, hy = add_held
    ga, gb = grid
    E1 = np.array(E1, copy=True)
    E2 = np.array(E2, copy=True)
    b = np.array(b, copy=True)
    W = np.array(W, copy=True)
    c = np.array(c, copy=True)
    W_add = np.array(W_add, copy=True)
    c_add = np.array(c_add, copy=True)
    if kind == "OPEN":
        params = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
        decay = {"E1", "E2", "W"}
    elif kind == "FROZEN":
        params = {"W": W, "c": c}
        decay = {"W"}
    else:
        raise ValueError(kind)
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    vel = {k: np.zeros_like(v) for k, v in params.items()}
    rows = []
    base_ans = None
    for step in range(0, 3001):
        if step in t16.SNAPS:
            shown_r, shown_n, _ = t16.score_pack(E1, E2, b, W, c, aa, bb, yy)
            new_r, new_n, _ = t16.score_pack(E1, E2, b, W, c, na, nb, ny)
            add_r, add_n, _ = t16.score_pack(E1, E2, b, W_add, c_add, ha, hb, hy)
            ans = answers(E1, E2, b, W_add, c_add, ga, gb)
            if base_ans is None:
                base_ans = ans
                differ = 0
            else:
                differ = int((ans != base_ans).sum())
            rows.append({
                "step": step,
                "shown": [shown_r, shown_n],
                "new": [new_r, new_n],
                "add": [add_r, add_n],
                "differ": differ,
            })
        if step == 3000:
            break
        if kind == "OPEN":
            pack = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
            grads = t16.full_grads(pack, aa, bb, yy)
        else:
            grads = t16.readout_grads(E1, E2, b, W, c, aa, bb, yy)
        t16.adam(params, grads, moment, vel, step + 1, decay)
    final = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c, "W_add": W_add, "c_add": c_add}
    return rows, final


def mix_grads(E1n, E2n, bn, W, c, sq_old, aa, bb, yy):
    n = len(yy)
    hidden_n = E1n[aa] + E2n[bb] + bn
    sq_n = hidden_n * hidden_n
    squared = np.concatenate([sq_old, sq_n], axis=1)
    out = squared @ W + c
    target = np.zeros((n, 55))
    target[np.arange(n), yy] = 1.0
    dout = (out - target) * (2.0 / (n * 55))
    k = E1n.shape[1]
    Wn = W[128:]
    dh = (dout @ Wn.T) * (2.0 * hidden_n)
    g_e1 = np.zeros_like(E1n)
    g_e2 = np.zeros_like(E2n)
    np.add.at(g_e1, aa, dh)
    np.add.at(g_e2, bb, dh)
    return {
        "E1n": g_e1,
        "E2n": g_e2,
        "bn": dh.sum(0),
        "W": squared.T @ dout,
        "c": dout.sum(0),
    }


def score_mix(E1, E2, b, E1n, E2n, bn, W, c, aa, bb, yy):
    old = (E1[aa] + E2[bb] + b) ** 2
    new = (E1n[aa] + E2n[bb] + bn) ** 2
    out = np.concatenate([old, new], axis=1) @ W + c
    return int((out.argmax(1) == yy).sum()), int(len(yy))


def train_mix(k, E1, E2, b, W_old, E1n0, E2n0, Wn0, bn0, sub_train, sub_held, add_grid, W_add, c_add):
    aa, bb, yy = sub_train
    na, nb, ny = sub_held
    ga, gb, gy = add_grid
    E1 = np.array(E1, copy=True)
    E2 = np.array(E2, copy=True)
    b = np.array(b, copy=True)
    E1n = np.array(E1n0[:, :k], copy=True)
    E2n = np.array(E2n0[:, :k], copy=True)
    bn = np.array(bn0[:k], copy=True)
    W = np.concatenate([np.array(W_old, copy=True), np.array(Wn0[:k], copy=True)], axis=0)
    c = np.zeros(55, dtype=np.float64)
    W_add = np.array(W_add, copy=True)
    c_add = np.array(c_add, copy=True)
    params = {"E1n": E1n, "E2n": E2n, "bn": bn, "W": W, "c": c}
    decay = {"E1n", "E2n", "W"}
    moment = {key: np.zeros_like(val) for key, val in params.items()}
    vel = {key: np.zeros_like(val) for key, val in params.items()}
    sq_old = (E1[aa] + E2[bb] + b) ** 2
    rows = []
    base_ans = None
    for step in range(0, 3001):
        if step in t16.SNAPS:
            shown_r, shown_n = score_mix(E1, E2, b, E1n, E2n, bn, W, c, aa, bb, yy)
            new_r, new_n = score_mix(E1, E2, b, E1n, E2n, bn, W, c, na, nb, ny)
            add_r, add_n, _ = t16.score_pack(E1, E2, b, W_add, c_add, ga, gb, gy)
            ans = answers(E1, E2, b, W_add, c_add, ga, gb)
            if base_ans is None:
                base_ans = ans.copy()
                differ = 0
            else:
                differ = int((ans != base_ans).sum())
            rows.append({
                "step": step,
                "shown": [shown_r, shown_n],
                "new": [new_r, new_n],
                "addAll": [add_r, add_n],
                "differ": differ,
            })
        if step == 3000:
            break
        grads = mix_grads(E1n, E2n, bn, W, c, sq_old, aa, bb, yy)
        t16.adam(params, grads, moment, vel, step + 1, decay)
    final = {
        "E1": E1, "E2": E2, "b": b, "E1n": E1n, "E2n": E2n, "bn": bn,
        "W": W, "c": c, "W_add": W_add, "c_add": c_add,
    }
    return rows, final


def train_practice(E1, E2, b, W, c, W_add, c_add, sub_train, sub_held, add_train, add_held, grid):
    aa, bb, yy = sub_train
    na, nb, ny = sub_held
    aa_a, bb_a, yy_a = add_train
    ha, hb, hy = add_held
    ga, gb = grid
    E1 = np.array(E1, copy=True)
    E2 = np.array(E2, copy=True)
    b = np.array(b, copy=True)
    W = np.array(W, copy=True)
    c = np.array(c, copy=True)
    W_add = np.array(W_add, copy=True)
    c_add = np.array(c_add, copy=True)
    params = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
    decay = {"E1", "E2", "W"}
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    vel = {k: np.zeros_like(v) for k, v in params.items()}
    rows = []
    base_ans = None
    for step in range(0, 3001):
        if step in t16.SNAPS:
            shown_r, shown_n, _ = t16.score_pack(E1, E2, b, W, c, aa, bb, yy)
            new_r, new_n, _ = t16.score_pack(E1, E2, b, W, c, na, nb, ny)
            add_r, add_n, _ = t16.score_pack(E1, E2, b, W_add, c_add, ha, hb, hy)
            ans = answers(E1, E2, b, W_add, c_add, ga, gb)
            if base_ans is None:
                base_ans = ans.copy()
                differ = 0
            else:
                differ = int((ans != base_ans).sum())
            rows.append({
                "step": step,
                "shown": [shown_r, shown_n],
                "new": [new_r, new_n],
                "add": [add_r, add_n],
                "differ": differ,
            })
        if step == 3000:
            break
        pack_sub = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
        g_sub = t16.full_grads(pack_sub, aa, bb, yy)
        pack_add = {"E1": E1, "E2": E2, "b": b, "W": W_add, "c": c_add}
        g_add = t16.full_grads(pack_add, aa_a, bb_a, yy_a)
        grads = {
            "E1": g_sub["E1"] + g_add["E1"],
            "E2": g_sub["E2"] + g_add["E2"],
            "b": g_sub["b"] + g_add["b"],
            "W": g_sub["W"],
            "c": g_sub["c"],
        }
        t16.adam(params, grads, moment, vel, step + 1, decay)
    final = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c, "W_add": W_add, "c_add": c_add}
    return rows, final


def save_run(kind, seed, final):
    path = HERE / "weights" / f"{kind}-{seed}.npz"
    np.savez(path, **final)


def switch_off(E1, E2, b, E1n, E2n, bn, W, c, train, held, which):
    aa, bb, yy = train
    na, nb, ny = held
    old_tr = (E1[aa] + E2[bb] + b) ** 2
    new_tr = (E1n[aa] + E2n[bb] + bn) ** 2
    old_h = (E1[na] + E2[nb] + b) ** 2
    new_h = (E1n[na] + E2n[nb] + bn) ** 2
    if which == "new":
        new_h = np.broadcast_to(new_tr.mean(0), new_h.shape).copy()
    elif which == "old":
        old_h = np.broadcast_to(old_tr.mean(0), old_h.shape).copy()
    else:
        raise ValueError(which)
    out = np.concatenate([old_h, new_h], axis=1) @ W + c
    return int((out.argmax(1) == ny).sum()), int(len(ny))


def unit_wave(col1, col2):
    if not np.any(col1) or not np.any(col2):
        return {"wave": False, "w": None, "absSin": None, "r1": None, "r2": None}
    best = None
    for w in t6.SPEEDS:
        coef1, r1, _ = t6.ls_r2(col1, t6.DESIGNS[w])
        coef2, r2, _ = t6.ls_r2(col2, t6.DESIGNS[w])
        score = r1 + r2
        if best is None or score > best[0]:
            best = (score, float(w), coef1, r1, coef2, r2)
    _, w, coef1, r1, coef2, r2 = best
    _, p1 = t6.amp_phase(coef1)
    _, p2 = t6.amp_phase(coef2)
    theta = p1 - p2
    return {
        "wave": bool(r1 >= 0.70 and r2 >= 0.70),
        "w": w,
        "absSin": abs(math.sin(theta)),
        "r1": r1,
        "r2": r2,
    }


def waves_of(E1n, E2n):
    return [unit_wave(E1n[:, u], E2n[:, u]) for u in range(E1n.shape[1])]


def stop(fails, results):
    say("STOPPED " + "; ".join(fails))
    dump("results-partial.json", {"fails": fails, "seeds": results})
    raise SystemExit(2)


def main():
    LOG.write_text("")
    (HERE / "weights").mkdir(exist_ok=True)
    say("FROM: Grok | TASK: Test 19 best of both | FILES: /workspace/src/lib/precision/test19_mix/")
    say(open(HERE / "step0.txt").read())
    say("PRACTICE loss = subtracting MSE + adding MSE, weights 1 and 1. ADD is not in the optimizer.")
    say("New SUB block is drawn as 55 x 16, then stored as unit rows (16 x 55).")
    t0 = time.time()
    fails = []
    expect = load_expect()
    grid_a = np.repeat(np.arange(28), 28)
    grid_b = np.tile(np.arange(28), 28)
    grid_y = grid_a + grid_b
    prepared = []
    pool_r = pool_n = 0
    for seed in SEEDS:
        z6 = np.load(T6 / f"weights-{seed}.npz")
        shown = pairs_of(z6["shown"])
        held = pairs_of(z6["held"])
        adder = {k: np.array(np.load(T7 / f"add-{seed}.npz")[k]) for k in ("E1", "E2", "b", "W", "c")}
        sub_train = t6.expand(shown, "sub")
        sub_held = t6.expand(held, "sub")
        add_train = t6.expand(shown, "add")
        add_held = t6.expand(held, "add")
        got_r, got_n, _ = t16.score_pack(
            adder["E1"], adder["E2"], adder["b"], adder["W"], adder["c"],
            add_held[0], add_held[1], add_held[2],
        )
        pool_r += got_r
        pool_n += got_n
        rng = np.random.default_rng(seed + 50021)
        W_sub = rng.normal(0.0, 1.0 / math.sqrt(128), size=(128, 55))
        saved = np.load(T16 / "weights" / f"sub0-{seed}.npy")
        same = checksum(W_sub) == checksum(saved) and np.array_equal(W_sub, saved)
        say(f"C3 {seed} board {checksum(W_sub)} saved {checksum(saved)} equal {same}")
        if not same:
            fails.append(f"C3 {seed} board != Test 16")
        E1n, E2n, Wn, bn = new_blocks(seed, adder["E1"], adder["E2"])
        np.savez(
            HERE / "weights" / f"new0-{seed}.npz",
            E1n=E1n, E2n=E2n, Wn=Wn, bn=bn,
        )
        prepared.append({
            "seed": seed,
            "adder": adder,
            "W_sub": W_sub,
            "sub_train": sub_train,
            "sub_held": sub_held,
            "add_train": add_train,
            "add_held": add_held,
            "E1n": E1n,
            "E2n": E2n,
            "Wn": Wn,
            "bn": bn,
            "step0add": [got_r, got_n],
        })
    say(f"C5 pooled held-out adding {pool_r}/{pool_n}")
    if (pool_r, pool_n) != (1560, 1571):
        fails.append(f"C5 {pool_r}/{pool_n}")
    if fails:
        stop(fails, [])

    results = []
    for item in prepared:
        seed = item["seed"]
        adder = item["adder"]
        seed_out = {"seed": seed, "step0add": item["step0add"], "arms": {}}
        say(f"train FROZEN {seed}")
        rows, final = train_base(
            "FROZEN", adder["E1"], adder["E2"], adder["b"], item["W_sub"], np.zeros(55),
            adder["W"], adder["c"], item["sub_train"], item["sub_held"], item["add_held"],
            (grid_a, grid_b),
        )
        bad = compare_c1("FROZEN", seed, rows, expect[seed]["FROZEN"])
        end = rows[-1]
        say(f"done FROZEN {seed} sub {end['new'][0]}/{end['new'][1]} shown {end['shown'][0]}/{end['shown'][1]} c1 {bad or 'ok'}")
        if bad:
            fails.extend(bad)
            stop(fails, results)
        save_run("FROZEN", seed, final)
        seed_out["arms"]["FROZEN"] = {
            "rows": rows,
            "N50": first_at(rows, 0.50),
            "N90": first_at(rows, 0.90),
        }

        say(f"train OPEN {seed}")
        rows, final = train_base(
            "OPEN", adder["E1"], adder["E2"], adder["b"], item["W_sub"], np.zeros(55),
            adder["W"], adder["c"], item["sub_train"], item["sub_held"], item["add_held"],
            (grid_a, grid_b),
        )
        bad = compare_c1("OPEN", seed, rows, expect[seed]["OPEN"])
        end = rows[-1]
        say(f"done OPEN {seed} sub {end['new'][0]}/{end['new'][1]} shown {end['shown'][0]}/{end['shown'][1]} add {end['add'][0]}/{end['add'][1]} differ {end['differ']} c1 {bad or 'ok'}")
        if bad:
            fails.extend(bad)
            stop(fails, results)
        move = {
            "E1": rms(final["E1"] - adder["E1"]) / rms(adder["E1"]),
            "E2": rms(final["E2"] - adder["E2"]) / rms(adder["E2"]),
        }
        say(f"R7 OPEN {seed} E1 {move['E1']:.16g} E2 {move['E2']:.16g}")
        save_run("OPEN", seed, final)
        seed_out["arms"]["OPEN"] = {
            "rows": rows,
            "N50": first_at(rows, 0.50),
            "N90": first_at(rows, 0.90),
            "R7": move,
        }

        for k, kind in ((16, "MIX-16"), (4, "MIX-4")):
            say(f"train {kind} {seed}")
            rows, final = train_mix(
                k, adder["E1"], adder["E2"], adder["b"], item["W_sub"],
                item["E1n"], item["E2n"], item["Wn"], item["bn"],
                item["sub_train"], item["sub_held"], (grid_a, grid_b, grid_y),
                adder["W"], adder["c"],
            )
            diffs = {
                "E1": float(np.max(np.abs(final["E1"] - adder["E1"]))),
                "E2": float(np.max(np.abs(final["E2"] - adder["E2"]))),
                "b": float(np.max(np.abs(final["b"] - adder["b"]))),
                "W_add": float(np.max(np.abs(final["W_add"] - adder["W"]))),
                "c_add": float(np.max(np.abs(final["c_add"] - adder["c"]))),
            }
            differ_max = max(row["differ"] for row in rows)
            say(
                f"C2 {kind} {seed} maxDiff {diffs} differMax {differ_max} "
                f"addAll {rows[0]['addAll']} end {rows[-1]['addAll']}"
            )
            if any(value != 0.0 for value in diffs.values()) or differ_max != 0:
                fails.append(f"C2 {kind} {seed} {diffs} differ {differ_max}")
            if kind == "MIX-4":
                saved0 = np.load(HERE / "weights" / f"new0-{seed}.npz")
                slice_diff = max(
                    float(np.max(np.abs(item["E1n"][:, :4] - saved0["E1n"][:, :4]))),
                    float(np.max(np.abs(item["E2n"][:, :4] - saved0["E2n"][:, :4]))),
                    float(np.max(np.abs(item["Wn"][:4] - saved0["Wn"][:4]))),
                    float(np.max(np.abs(item["bn"][:4] - saved0["bn"][:4]))),
                )
                say(f"C4 {seed} step0 first4 vs MIX-16 block {slice_diff}")
                if slice_diff != 0.0:
                    fails.append(f"C4 {seed} {slice_diff}")
            if fails:
                save_run(kind, seed, final)
                stop(fails, results)
            off_new = switch_off(
                final["E1"], final["E2"], final["b"], final["E1n"], final["E2n"], final["bn"],
                final["W"], final["c"], item["sub_train"], item["sub_held"], "new",
            )
            off_old = switch_off(
                final["E1"], final["E2"], final["b"], final["E1n"], final["E2n"], final["bn"],
                final["W"], final["c"], item["sub_train"], item["sub_held"], "old",
            )
            wave = waves_of(final["E1n"], final["E2n"])
            say(f"R5 {kind} {seed} newOff {off_new[0]}/{off_new[1]} oldOff {off_old[0]}/{off_old[1]}")
            n_wave = sum(1 for row in wave if row["wave"])
            say(f"R6 {kind} {seed} waves {n_wave}/{k}")
            for u, row in enumerate(wave):
                say(
                    f"R6 {kind} {seed} u {u} wave {row['wave']} w {row['w']} "
                    f"absSin {row['absSin']} r1 {row['r1']} r2 {row['r2']}"
                )
            end = rows[-1]
            say(f"done {kind} {seed} sub {end['new'][0]}/{end['new'][1]} shown {end['shown'][0]}/{end['shown'][1]}")
            save_run(kind, seed, final)
            seed_out["arms"][kind] = {
                "rows": rows,
                "N50": first_at(rows, 0.50),
                "N90": first_at(rows, 0.90),
                "R5": {"newOff": list(off_new), "oldOff": list(off_old)},
                "R6": wave,
                "C2": diffs,
                "differMax": differ_max,
            }

        say(f"train PRACTICE {seed}")
        rows, final = train_practice(
            adder["E1"], adder["E2"], adder["b"], item["W_sub"], np.zeros(55),
            adder["W"], adder["c"], item["sub_train"], item["sub_held"],
            item["add_train"], item["add_held"], (grid_a, grid_b),
        )
        end = rows[-1]
        move = {
            "E1": rms(final["E1"] - adder["E1"]) / rms(adder["E1"]),
            "E2": rms(final["E2"] - adder["E2"]) / rms(adder["E2"]),
        }
        rules = t16.rule_counts(final["E1"], final["E2"], final["W_add"], final["W"])
        rules = {key: rules[key] for key in ("waves", "add", "sub", "both")}
        say(
            f"done PRACTICE {seed} sub {end['new'][0]}/{end['new'][1]} "
            f"shown {end['shown'][0]}/{end['shown'][1]} add {end['add'][0]}/{end['add'][1]} "
            f"differ {end['differ']}"
        )
        say(f"R7 PRACTICE {seed} E1 {move['E1']:.16g} E2 {move['E2']:.16g}")
        say(f"R8 PRACTICE {seed} waves {rules['waves']} add {rules['add']} sub {rules['sub']} both {rules['both']}")
        save_run("PRACTICE", seed, final)
        seed_out["arms"]["PRACTICE"] = {
            "rows": rows,
            "N50": first_at(rows, 0.50),
            "N90": first_at(rows, 0.90),
            "R7": move,
            "R8": rules,
        }
        results.append(seed_out)
        dump("results-partial.json", {"fails": fails, "seeds": results})
        say(f"seed {seed} elapsed {time.time() - t0:.1f}s")

    marks = mark_table(results)
    dump("results.json", {"fails": fails, "seeds": results, "marks": marks})
    say(f"MARKS {json.dumps(marks)}")
    say(f"finished elapsed {time.time() - t0:.1f}s fails {fails or 'none'}")


def mark_table(results):
    def end_new(seed_row, kind):
        row = seed_row["arms"][kind]["rows"][-1]
        return row["new"][0], row["new"][1]

    def reached(seed_row, kind):
        return seed_row["arms"][kind]["N90"] is not None

    marks = {}
    for num, kind in ((1, "MIX-16"), (2, "MIX-4"), (4, "PRACTICE")):
        detail = []
        hit = 0
        for seed_row in results:
            ok = reached(seed_row, kind)
            hit += int(ok)
            right, n = end_new(seed_row, kind)
            detail.append({
                "seed": seed_row["seed"],
                "pass": ok,
                "N90": seed_row["arms"][kind]["N90"],
                "end": [right, n],
            })
        marks[f"mark{num}"] = {"pass": hit >= 6, "count": hit, "detail": detail}

    detail = []
    hit = 0
    for seed_row in results:
        mix_r, mix_n = end_new(seed_row, "MIX-16")
        open_r, open_n = end_new(seed_row, "OPEN")
        gap = (Fraction(open_r, open_n) - Fraction(mix_r, mix_n)) * 100
        ok = gap <= 2
        hit += int(ok)
        detail.append({
            "seed": seed_row["seed"],
            "pass": ok,
            "mix": [mix_r, mix_n],
            "open": [open_r, open_n],
            "gapPoints": str(gap),
        })
    marks["mark3"] = {"pass": hit >= 6, "count": hit, "detail": detail}

    detail = []
    hit = 0
    for seed_row in results:
        row = seed_row["arms"]["PRACTICE"]["rows"][-1]
        add_r, add_n = row["add"]
        ok = Fraction(add_r, add_n) >= Fraction(95, 100)
        hit += int(ok)
        detail.append({
            "seed": seed_row["seed"],
            "pass": ok,
            "add": [add_r, add_n],
        })
    marks["mark5"] = {"pass": hit >= 6, "count": hit, "detail": detail}

    detail = []
    hit = 0
    for seed_row in results:
        differ = seed_row["arms"]["PRACTICE"]["rows"][-1]["differ"]
        ok = differ == 0
        hit += int(ok)
        detail.append({"seed": seed_row["seed"], "pass": ok, "differ": differ})
    marks["mark6"] = {"pass": hit >= 6, "count": hit, "detail": detail}
    return marks


if __name__ == "__main__":
    main()
