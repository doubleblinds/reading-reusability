"""Test 16. Frozen base. A finished adder keeps its tables. A new board learns subtracting.

The adding-rule count uses the second reading's sum match (s >= 0.80 and
rout >= 0.50) through the adding board. The subtracting-rule count uses its
difference match (g >= 0.80 and rout >= 0.50) through the subtracting board.
Wave units are the kept units: one shared frequency, both tables R^2 >= 0.70.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test6"))
import run_test6 as t6
import second_reading as sr

HERE = Path(__file__).parent
T6 = HERE.parent / "test6"
T7 = HERE.parent / "test7"
LOG = HERE / "session.txt"
SEEDS = list(range(401, 409))
SNAPS = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 350, 500]
SNAPS += list(range(750, 3001, 250))
assert len(SNAPS) == 25
B1, B2, EPS = 0.9, 0.999, 1e-8
LR, WD = 0.005, 0.1


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def pairs_of(arr):
    return [tuple(int(x) for x in row) for row in arr]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def checksum(arr):
    raw = np.ascontiguousarray(arr).tobytes()
    return hashlib.sha256(raw).hexdigest()[:16]


def expand_all(task):
    aa = np.repeat(np.arange(28), 28)
    bb = np.tile(np.arange(28), 28)
    yy = (aa + bb) if task == "add" else (aa - bb + 27)
    return aa, bb, yy


def score_pack(E1, E2, b, W, c, aa, bb, yy):
    hidden = E1[aa] + E2[bb]
    if b is not None:
        hidden = hidden + b
    out = (hidden * hidden) @ W + c
    return int((out.argmax(1) == yy).sum()), int(len(yy)), out


def adam(params, grads, moment, vel, step, decay):
    c1 = 1 - B1**step
    c2 = 1 - B2**step
    for key in params:
        g = grads[key]
        moment[key] = B1 * moment[key] + (1 - B1) * g
        vel[key] = B2 * vel[key] + (1 - B2) * g * g
        params[key] -= LR * (moment[key] / c1) / (np.sqrt(vel[key] / c2) + EPS)
        if key in decay:
            params[key] -= LR * WD * params[key]


def readout_grads(E1, E2, b, W, c, aa, bb, yy):
    n = len(yy)
    hidden = E1[aa] + E2[bb] + b
    squared = hidden * hidden
    out = squared @ W + c
    target = np.zeros((n, 55))
    target[np.arange(n), yy] = 1.0
    dout = (out - target) * (2.0 / (n * 55))
    return {"W": squared.T @ dout, "c": dout.sum(0)}


def full_grads(pack, aa, bb, yy):
    _, grad = t6.loss_grad(pack, aa, bb, yy)
    return grad


def fit_units(E1, E2, W, task):
    designs = t6.DESIGNS_D if task == "sub" else t6.DESIGNS_S
    rows = []
    for u in range(E1.shape[1]):
        c1 = E1[:, u]
        c2 = E2[:, u]
        if not np.any(c1) or not np.any(c2):
            rows.append({"u": u, "kept": False})
            continue
        best = None
        for w in t6.SPEEDS:
            coef1, r1, _ = t6.ls_r2(c1, t6.DESIGNS[w])
            coef2, r2, _ = t6.ls_r2(c2, t6.DESIGNS[w])
            if best is None or (r1 + r2) > best[0]:
                best = (r1 + r2, float(w), coef1, r1, coef2, r2)
        _, w, coef1, r1, coef2, r2 = best
        if r1 < 0.70 or r2 < 0.70:
            rows.append({"u": u, "kept": False, "r1": r1, "r2": r2})
            continue
        out_coef, rout, _ = t6.ls_r2(W[u], designs[w])
        _, p1 = t6.amp_phase(coef1)
        _, p2 = t6.amp_phase(coef2)
        _, po = t6.amp_phase(out_coef)
        g = math.cos(po - (p1 - p2))
        s = math.cos(po - (p1 + p2))
        rows.append({
            "u": u, "kept": True, "w": w, "r1": r1, "r2": r2, "rout": rout,
            "g": g, "s": s, "p1": p1, "p2": p2,
            "addRule": s >= 0.80 and rout >= 0.50,
            "subRule": g >= 0.80 and rout >= 0.50,
        })
    return rows


def wave_rows(E1, E2):
    """Shared-frequency wave units. The board is not used."""
    dummy = np.zeros((E1.shape[1], 55))
    return [row for row in fit_units(E1, E2, dummy, "add") if row.get("kept")]


def alignment(E1, E2):
    rows = wave_rows(E1, E2)
    if not rows:
        return 0, 0
    hit = 0
    for row in rows:
        theta = row["p1"] - row["p2"]
        if abs(math.sin(theta)) >= 0.5:
            hit += 1
    return hit, len(rows)


def rule_counts(E1, E2, W_add, W_sub):
    waves = wave_rows(E1, E2)
    wave_ids = {row["u"] for row in waves}
    add_rows = fit_units(E1, E2, W_add, "add")
    sub_rows = fit_units(E1, E2, W_sub, "sub")
    add_ids = {row["u"] for row in add_rows if row.get("addRule")}
    sub_ids = {row["u"] for row in sub_rows if row.get("subRule")}
    return {
        "waves": len(wave_ids),
        "add": len(add_ids),
        "sub": len(sub_ids),
        "both": len(add_ids & sub_ids),
        "subIds": sorted(sub_ids),
    }


def freeze_score(E1, E2, b, W, c, shown_ab, held_ab, live):
    aa, bb, yy = shown_ab
    na, nb, ny = held_ab
    shown_sq = (E1[aa] + E2[bb] + b) ** 2
    mean_sq = shown_sq.mean(0)
    new_sq = (E1[na] + E2[nb] + b) ** 2
    frozen = ~live
    new_sq = new_sq.copy()
    new_sq[:, frozen] = mean_sq[frozen]
    said = new_sq @ W + c
    return int((said.argmax(1) == ny).sum()), int(len(ny))


def first_at(rows, bar, key="new"):
    for row in rows:
        if row[key][0] / row[key][1] >= bar:
            return row["step"]
    return None


def train_one(kind, E1, E2, b, W, c, W_add, c_add, shown, held, seed):
    aa, bb, yy = t6.expand(shown, "sub")
    na, nb, ny = t6.expand(held, "sub")
    aa_a, bb_a, yy_a = t6.expand(shown, "add")
    na_a, nb_a, ny_a = t6.expand(held, "add")
    E1 = np.array(E1, copy=True)
    E2 = np.array(E2, copy=True)
    b = np.array(b, copy=True)
    W = np.array(W, copy=True)
    c = np.array(c, copy=True)
    W_add = np.array(W_add, copy=True)
    c_add = np.array(c_add, copy=True)
    E1_0 = E1.copy()
    E2_0 = E2.copy()
    b_0 = b.copy()
    open_body = kind in ("OPEN", "QUIET-OPEN")
    if open_body:
        params = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
        decay = {"E1", "E2", "W"}
    else:
        params = {"W": W, "c": c}
        decay = {"W"}
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    vel = {k: np.zeros_like(v) for k, v in params.items()}
    rows = []
    want = set(SNAPS)
    sym = []
    for step in range(0, 3001):
        if step in want:
            shown_r, shown_n, _ = score_pack(E1, E2, b, W, c, aa, bb, yy)
            new_r, new_n, _ = score_pack(E1, E2, b, W, c, na, nb, ny)
            add_r, add_n, _ = score_pack(E1, E2, b, W_add, c_add, na_a, nb_a, ny_a)
            row = {
                "step": step,
                "shown": [shown_r, shown_n],
                "new": [new_r, new_n],
                "add": [add_r, add_n],
            }
            if kind == "HAND-BUILT":
                grid_a = np.repeat(np.arange(28), 28)
                grid_b = np.tile(np.arange(28), 28)
                _, _, outs = score_pack(E1, E2, b, W, c, grid_a, grid_b, np.zeros(784, dtype=int))
                cube = outs.reshape(28, 28, 55)
                gap = float(np.max(np.abs(cube - np.transpose(cube, (1, 0, 2)))))
                row["sym"] = gap
                sym.append(gap)
            rows.append(row)
        if step == 3000:
            break
        if open_body:
            pack = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}
            grads = full_grads(pack, aa, bb, yy)
        else:
            grads = readout_grads(E1, E2, b, W, c, aa, bb, yy)
        adam(params, grads, moment, vel, step + 1, decay)
    final = {
        "E1": E1, "E2": E2, "b": b, "W": W, "c": c,
        "W_add": W_add, "c_add": c_add,
        "E1_0": E1_0, "E2_0": E2_0, "b_0": b_0,
    }
    return rows, final, sym


def save_net(path, final, hand):
    payload = {
        "E1": final["E1"], "E2": final["E2"], "W": final["W"], "c": final["c"],
    }
    if not hand:
        payload["b"] = final["b"]
        payload["W_add"] = final["W_add"]
        payload["c_add"] = final["c_add"]
    np.savez(path, **payload)


def main():
    LOG.write_text("")
    (HERE / "weights").mkdir(exist_ok=True)
    say("test 16 frozen base")
    say(f"snapshots {len(SNAPS)}")
    fails = []

    hand = t6.built("add")
    all_a, all_b, all_y = expand_all("add")
    hand_right, hand_n, _ = score_pack(hand["E1"], hand["E2"], hand["b"], hand["W"], hand["c"], all_a, all_b, all_y)
    say(f"C5 hand-built adding {hand_right}/{hand_n}")
    if (hand_right, hand_n) != (784, 784):
        fails.append(f"C5 {hand_right}/{hand_n}")
        say("stopped: " + "; ".join(fails))
        return

    adding = json.loads((T7 / "adding.json").read_text())
    expect = {}
    for run in adding:
        end = [row for row in run["rows"] if row["step"] == 20000][0]
        expect[run["seed"]] = (end["newRight"], end["newN"])

    prepared = []
    pool_r = pool_n = 0
    for seed in SEEDS:
        z6 = np.load(T6 / f"weights-{seed}.npz")
        shown = pairs_of(z6["shown"])
        held = pairs_of(z6["held"])
        adder = {k: np.array(np.load(T7 / f"add-{seed}.npz")[k]) for k in ("E1", "E2", "b", "W", "c")}
        na, nb, ny = t6.expand(held, "add")
        got_r, got_n, _ = score_pack(adder["E1"], adder["E2"], adder["b"], adder["W"], adder["c"], na, nb, ny)
        want_r, want_n = expect[seed]
        say(f"C1 {seed} {got_r}/{got_n} test7 {want_r}/{want_n}")
        if (got_r, got_n) != (want_r, want_n):
            fails.append(f"C1 {seed} {got_r}/{got_n} != {want_r}/{want_n}")
        pool_r += got_r
        pool_n += got_n
        rng = np.random.default_rng(seed + 50021)
        W_sub = rng.normal(0, 1 / math.sqrt(128), size=(128, 55))
        c_sub = np.zeros(55)
        W_hand = rng.normal(0, 1 / 9, size=(81, 55))
        c_hand = np.zeros(55)
        fresh = t6.init(np.random.default_rng(seed + 10007))
        s1 = rms(adder["E1"]) / rms(fresh["E1"])
        s2 = rms(adder["E2"]) / rms(fresh["E2"])
        quiet = {
            "E1": fresh["E1"] * s1,
            "E2": fresh["E2"] * s2,
            "b": np.zeros(128),
        }
        say(f"quiet scales {seed} {s1:.6f} {s2:.6f}")
        prepared.append({
            "seed": seed, "shown": shown, "held": held, "adder": adder,
            "W_sub": W_sub, "c_sub": c_sub, "W_hand": W_hand, "c_hand": c_hand,
            "quiet": quiet, "scale": [s1, s2],
        })
    say(f"C1 pooled {pool_r}/{pool_n}")
    if (pool_r, pool_n) != (1560, 1571):
        fails.append(f"C1 pooled {pool_r}/{pool_n}")
    if fails:
        say("stopped: " + "; ".join(fails))
        return

    hand_hit, hand_nwave = alignment(hand["E1"][:, :81], hand["E2"][:, :81])
    say(f"R7 HAND-BUILT {hand_hit}/{hand_nwave}")

    results = []
    for item in prepared:
        seed = item["seed"]
        board_sum = float(item["W_sub"].sum())
        board_hash = checksum(item["W_sub"])
        say(f"C3 {seed} board {board_hash} sum {board_sum:.10f}")
        np.save(HERE / "weights" / f"sub0-{seed}.npy", item["W_sub"])
        np.save(HERE / "weights" / f"sub0-hand-{seed}.npy", item["W_hand"])
        hit, nwave = alignment(item["adder"]["E1"], item["adder"]["E2"])
        say(f"R7 adder {seed} {hit}/{nwave}")
        arms = {}
        bodies = {
            "FROZEN": (item["adder"]["E1"], item["adder"]["E2"], item["adder"]["b"]),
            "OPEN": (item["adder"]["E1"], item["adder"]["E2"], item["adder"]["b"]),
            "QUIET-FROZEN": (item["quiet"]["E1"], item["quiet"]["E2"], item["quiet"]["b"]),
            "QUIET-OPEN": (item["quiet"]["E1"], item["quiet"]["E2"], item["quiet"]["b"]),
        }
        for kind, (E1, E2, b) in bodies.items():
            say(f"train {kind} {seed}")
            rows, final, _ = train_one(
                kind, E1, E2, b, item["W_sub"], item["c_sub"],
                item["adder"]["W"], item["adder"]["c"],
                item["shown"], item["held"], seed,
            )
            if checksum(final["W"]) and kind != "OPEN":
                pass
            start_hash = checksum(item["W_sub"])
            say(f"C3 {kind} {seed} start {start_hash}")
            if start_hash != board_hash:
                fails.append(f"C3 {kind} {seed}")
            save_net(HERE / "weights" / f"{kind}-{seed}.npz", final, False)
            end = rows[-1]
            say(
                f"done {kind} {seed} sub {end['new'][0]}/{end['new'][1]} "
                f"shown {end['shown'][0]}/{end['shown'][1]} add {end['add'][0]}/{end['add'][1]}"
            )
            arms[kind] = {"rows": rows, "final": final}
            if fails:
                say("stopped: " + "; ".join(fails))
                return
        say(f"train HAND-BUILT {seed}")
        h_rows, h_final, sym = train_one(
            "HAND-BUILT", hand["E1"][:, :81], hand["E2"][:, :81], np.zeros(81),
            item["W_hand"], item["c_hand"], hand["W"][:81], hand["c"],
            item["shown"], item["held"], seed,
        )
        worst = max(sym) if sym else 0.0
        say(f"C4 {seed} largest symmetry gap {worst:.3e}")
        if worst > 1e-12:
            fails.append(f"C4 {seed} {worst}")
            say("stopped: " + "; ".join(fails))
            return
        save_net(HERE / "weights" / f"HAND-BUILT-{seed}.npz", h_final, True)
        hend = h_rows[-1]
        say(f"done HAND-BUILT {seed} sub {hend['new'][0]}/{hend['new'][1]} shown {hend['shown'][0]}/{hend['shown'][1]}")
        frozen = arms["FROZEN"]["final"]
        base = item["adder"]
        diffs = {
            "E1": float(np.max(np.abs(frozen["E1"] - base["E1"]))),
            "E2": float(np.max(np.abs(frozen["E2"] - base["E2"]))),
            "b": float(np.max(np.abs(frozen["b"] - base["b"]))),
            "W_add": float(np.max(np.abs(frozen["W_add"] - base["W"]))),
            "c_add": float(np.max(np.abs(frozen["c_add"] - base["c"]))),
        }
        say(f"C2 {seed} max diff {diffs}")
        if any(value != 0.0 for value in diffs.values()):
            fails.append(f"C2 weights {seed} {diffs}")
        add_scores = [tuple(row["add"]) for row in arms["FROZEN"]["rows"]]
        if any(score != add_scores[0] for score in add_scores):
            fails.append(f"C2 adding moved {seed}")
        if fails:
            say("stopped: " + "; ".join(fails))
            return
        results.append({
            "seed": seed, "arms": arms, "hand": {"rows": h_rows, "final": h_final, "sym": worst},
            "align": [hit, nwave], "diffs": diffs,
        })

    # readings that need the fits
    summary = []
    for item in results:
        seed = item["seed"]
        block = {"seed": seed, "align": item["align"], "handSym": item["hand"]["sym"]}
        for kind in ("FROZEN", "OPEN", "QUIET-FROZEN", "QUIET-OPEN", "HAND-BUILT"):
            rows = item["hand"]["rows"] if kind == "HAND-BUILT" else item["arms"][kind]["rows"]
            n50 = first_at(rows, 0.50)
            n90 = first_at(rows, 0.90)
            end = rows[-1]
            block[kind] = {
                "rows": [{k: row[k] for k in row if k != "sym"} for row in rows],
                "N50": n50, "N90": n90,
                "endNew": end["new"], "endShown": end["shown"], "endAdd": end["add"],
            }
            say(f"R2 {kind} {seed} N50 {n50} N90 {n90}")
        frozen_f = item["arms"]["FROZEN"]["final"]
        open_f = item["arms"]["OPEN"]["final"]
        rel1 = rms(open_f["E1"] - open_f["E1_0"]) / rms(open_f["E1_0"])
        rel2 = rms(open_f["E2"] - open_f["E2_0"]) / rms(open_f["E2_0"])
        bmove = rms(open_f["b"] - open_f["b_0"])
        say(f"R4 {seed} E1 {rel1:.6e} E2 {rel2:.6e} bias {bmove:.6e}")
        block["R4"] = [rel1, rel2, bmove]
        for kind, final in (("FROZEN", frozen_f), ("OPEN", open_f)):
            counts = rule_counts(final["E1"], final["E2"], final["W_add"], final["W"])
            say(f"R5 {kind} {seed} waves {counts['waves']} add {counts['add']} sub {counts['sub']} both {counts['both']}")
            block[kind]["R5"] = {k: counts[k] for k in ("waves", "add", "sub", "both")}
            if kind == "FROZEN":
                shown = t6.expand(next(p["shown"] for p in prepared if p["seed"] == seed), "sub")
                held = t6.expand(next(p["held"] for p in prepared if p["seed"] == seed), "sub")
                live = np.zeros(128, dtype=bool)
                live[counts["subIds"]] = True
                only, n_only = freeze_score(final["E1"], final["E2"], final["b"], final["W"], final["c"], shown, held, live)
                rest, n_rest = freeze_score(final["E1"], final["E2"], final["b"], final["W"], final["c"], shown, held, ~live)
                say(f"R6 {seed} rule-only {only}/{n_only} rest-only {rest}/{n_rest}")
                block["R6"] = {"rule": [only, n_only], "rest": [rest, n_rest]}
        h = item["hand"]
        block["R8"] = {
            "sym": h["sym"],
            "new": h["rows"][-1]["new"],
            "shown": h["rows"][-1]["shown"],
        }
        say(f"R8 {seed} sym {h['sym']:.3e} new {h['rows'][-1]['new'][0]}/{h['rows'][-1]['new'][1]} shown {h['rows'][-1]['shown'][0]}/{h['rows'][-1]['shown'][1]}")
        summary.append(block)
        (HERE / "results.json").write_text(json.dumps({
            "handAlign": [hand_hit, hand_nwave],
            "seeds": [{k: v for k, v in row.items()} for row in summary],
        }))

    def earlier(frozen_step, quiet_step):
        if frozen_step is None:
            return False
        if quiet_step is None:
            return True
        return SNAPS.index(frozen_step) < SNAPS.index(quiet_step)

    m1 = [row["seed"] for row in summary if row["FROZEN"]["N90"] is not None]
    m2 = [row["seed"] for row in summary if earlier(row["FROZEN"]["N50"], row["QUIET-OPEN"]["N50"])]
    m3 = [row["seed"] for row in summary if row["OPEN"]["endAdd"][0] / row["OPEN"]["endAdd"][1] >= 0.90]
    m4 = [row["seed"] for row in summary if row["QUIET-FROZEN"]["N90"] is not None]
    say(f"mark1 {len(m1)}/8 {m1}")
    say(f"mark2 {len(m2)}/8 {m2}")
    say(f"mark3 {len(m3)}/8 {m3}")
    say(f"mark4 {len(m4)}/8 {m4}")
    say("wrote results")


if __name__ == "__main__":
    main()
