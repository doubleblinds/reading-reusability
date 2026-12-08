"""Test 7B. First 3,000 subtracting steps, four arms. Fresh optimiser.

Choices written before the first run:
- Every arm starts Adam with both running averages at zero and step count 1.
- Arm A is rebuilt with numpy Generator(seed + 10007), the Test 6 draw.
- Arm C uses the permutation saved in Test 7. It is checked against
  Generator(20261011 + seed).permutation(28) before use.
- Arm D multiplies each of table one, table two and the output weights by
  one number, rms(adder) / rms(fresh). Biases stay 0.
- A tied peak sign-flip share is reported at the earliest snapshot.
- Two dials are close when the absolute speed difference is at most pi/28.
- OWN and OTHER use this start's step-20,000 units whose R-squared is at
  least 0.70. OTHER compares those units with the next start's best speed
  on the same unit, whether or not that other unit itself clears 0.70.
"""

import json
import math
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test6"))
import run_test6 as t6

HERE = Path(__file__).parent
T6 = HERE.parent / "test6"
T7 = HERE.parent / "test7"
LOG = HERE / "session.txt"
SEEDS = list(range(401, 409))
SNAPS = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 250, 350, 500]
SNAPS += list(range(750, 3001, 250))
assert len(SNAPS) == 25
EARLY = [s for s in SNAPS if s <= 500]
assert len(EARLY) == 15
CHECK = [250, 500] + list(range(750, 3001, 250))
DIAL_STEPS = [0, 10, 50, 100, 250, 500, 1000, 2000, 3000]
CLOSE = math.pi / 28


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def pairs_of(arr):
    return [tuple(int(x) for x in row) for row in arr]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def copy_pack(pack):
    return {k: np.array(v, copy=True) for k, v in pack.items()}


def load_split(seed):
    z = np.load(T6 / f"weights-{seed}.npz")
    return pairs_of(z["shown"]), pairs_of(z["held"])


def line_of(arm, row):
    return (
        f"{arm} {row['seed']} {row['step']} {row['shownRight']}/{row['shownN']} "
        f"{row['newRight']}/{row['newN']} ord {row['orderGap']:.4f} "
        f"flip {row['flipGap']:.4f} signflip {row['signflip']}/{row['signCards']}"
    )


def read_now(pack, aa, bb, yy, na, nb, ny, cards, denom):
    sout, _ = t6.forward(pack, aa, bb)
    nout, _ = t6.forward(pack, na, nb)
    pos = {(a, b): i for i, (a, b) in enumerate(zip(na.tolist(), nb.tolist()))}
    table = np.vstack([nout[pos[card]] for card in cards])
    order, flip = t6.gaps(table, cards, denom)
    sign = 0
    for a, b in cards:
        if a != b and int(nout[pos[(a, b)]].argmax()) == (b - a + 27):
            sign += 1
    unequal = sum(1 for a, b in cards if a != b)
    return {
        "shownRight": int((sout.argmax(1) == yy).sum()),
        "shownN": int(len(yy)),
        "newRight": int((nout.argmax(1) == ny).sum()),
        "newN": int(len(ny)),
        "orderGap": float(order),
        "flipGap": float(flip),
        "signflip": sign,
        "signCards": unequal,
    }


def train(pack, shown, held, seed, arm, keep_steps):
    aa, bb, yy = t6.expand(shown, "sub")
    na, nb, ny = t6.expand(held, "sub")
    cards = t6.card_list(held)
    denom = t6.denom_index(cards)
    moment, vel = t6.zeros_like(pack), t6.zeros_like(pack)
    rows = []
    kept = {}
    want = set(SNAPS)
    for step in range(0, 3001):
        if step in want:
            row = read_now(pack, aa, bb, yy, na, nb, ny, cards, denom)
            row["seed"] = seed
            row["step"] = step
            row["arm"] = arm
            rows.append(row)
            if step in keep_steps:
                kept[step] = copy_pack(pack)
        if step == 3000:
            break
        _, grad = t6.loss_grad(pack, aa, bb, yy)
        t6.adamw(pack, grad, moment, vel, step + 1)
    return rows, kept


def n50_of(rows):
    for row in rows:
        if row["newRight"] / row["newN"] >= 0.50:
            return row["step"]
    return "never"


def peak(rows):
    best = None
    for row in rows:
        share = row["signflip"] / row["signCards"]
        if best is None or share > best[0]:
            best = (share, row["step"], row["signflip"], row["signCards"])
    return {"share": best[0], "step": best[1], "signflip": best[2], "cards": best[3]}


def best_waves(table):
    Y = np.asarray(table, dtype=np.float64)
    centered = Y - Y.mean(0)
    ss_tot = np.sum(centered * centered, 0)
    best_ss = np.full(Y.shape[1], np.inf)
    best_w = np.full(Y.shape[1], np.nan)
    for w in t6.SPEEDS:
        X = t6.DESIGNS[w]
        coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
        resid = Y - X @ coef
        ss = np.sum(resid * resid, 0)
        take = ss < best_ss
        best_ss = np.where(take, ss, best_ss)
        best_w = np.where(take, w, best_w)
    r2 = np.where(ss_tot < 1e-18, 0.0, 1.0 - best_ss / ss_tot)
    return best_w, r2


def check_fit(pack):
    got_w, got_r = best_waves(pack["E1"])
    for u in (0, 17, 80, 127):
        w, _, r2 = t6.best_column(pack["E1"][:, u])
        if abs(float(got_w[u]) - float(w)) > 1e-9 or abs(float(got_r[u]) - float(r2)) > 1e-8:
            raise RuntimeError(f"fit mismatch unit {u}")


def share_close(cur_w, final_w, mask):
    hit = np.abs(cur_w - final_w) <= CLOSE
    n = int(mask.sum())
    k = int(hit[mask].sum()) if n else 0
    return k, n


def conv(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    if not LOG.exists():
        LOG.write_text("")
    say("test 7b start")
    say(f"snapshots {len(SNAPS)} close {CLOSE:.6f}")
    probe = t6.init(np.random.default_rng(401 + 10007))
    check_fit(probe)
    say("fit check passed")

    saved6 = json.loads((T6 / "test6-results.json").read_text())
    by6 = {run["seed"]: {row["step"]: row for row in run["rows"]} for run in saved6["runs"]}

    runs = []
    dial_packs = {seed: {} for seed in SEEDS}
    scales = {}
    lines = []
    mismatches = []

    for seed in SEEDS:
        shown, held = load_split(seed)
        fresh = t6.init(np.random.default_rng(seed + 10007))
        adder = {k: np.load(T7 / f"add-{seed}.npz")[k] for k in ("E1", "E2", "b", "W", "c")}
        zc = np.load(T7 / f"subC-{seed}.npz")
        regen = np.random.default_rng(20261011 + seed).permutation(28)
        if not np.array_equal(zc["perm"], regen):
            say(f"shuffle mismatch seed {seed}")
            say("stopped")
            return
        scrambled = copy_pack(adder)
        scrambled["E1"] = scrambled["E1"][regen]
        scrambled["E2"] = scrambled["E2"][regen]
        quiet = copy_pack(fresh)
        three = []
        for key in ("E1", "E2", "W"):
            number = rms(adder[key]) / rms(fresh[key])
            quiet[key] = quiet[key] * number
            three.append(number)
        scales[seed] = three
        say(f"seed {seed} scales {three[0]:.6f} {three[1]:.6f} {three[2]:.6f}")
        arms = {"A": fresh, "B": adder, "C": scrambled, "D": quiet}
        for arm in ("A", "B", "C", "D"):
            say(f"train {arm} {seed}")
            keep = set(DIAL_STEPS) if arm == "A" else set()
            rows, kept = train(arms[arm], shown, held, seed, arm, keep)
            if arm == "A":
                dial_packs[seed] = kept
                for step in CHECK:
                    got = next(r for r in rows if r["step"] == step)
                    old = by6[seed][step]
                    same = (
                        got["shownRight"] == old["shownRight"]
                        and got["newRight"] == old["newRight"]
                        and got["signflip"] == old["signflip"]
                        and f"{got['orderGap']:.4f}" == f"{old['orderGap']:.4f}"
                        and f"{got['flipGap']:.4f}" == f"{old['flipGap']:.4f}"
                    )
                    if not same:
                        mismatches.append((seed, step, line_of("A", got), t6.line_of(old)))
            info = {
                "seed": seed,
                "arm": arm,
                "rows": rows,
                "N50": n50_of(rows),
                "P": peak(rows),
            }
            runs.append(info)
            lines.extend(line_of(arm, r) for r in rows)
            say(f"done {arm} {seed} N50 {info['N50']} P {info['P']['signflip']}/{info['P']['cards']}@{info['P']['step']}")
        (HERE / "lines.txt").write_text("\n".join(lines) + "\n")

    say(f"arm A check mismatches {len(mismatches)}")
    for item in mismatches[:8]:
        say(f"mismatch {item}")

    finals = {}
    for seed in SEEDS:
        z = np.load(T6 / f"weights-{seed}.npz")
        finals[seed] = {
            "E1": best_waves(z["E1"]),
            "E2": best_waves(z["E2"]),
        }
    part2 = []
    for i, seed in enumerate(SEEDS):
        nxt = SEEDS[(i + 1) % len(SEEDS)]
        row = {"seed": seed, "next": nxt, "tables": {}}
        for table in ("E1", "E2"):
            final_w, final_r = finals[seed][table]
            other_w, _ = finals[nxt][table]
            mask = final_r >= 0.70
            steps = []
            for step in DIAL_STEPS:
                cur_w, _ = best_waves(dial_packs[seed][step][table])
                own_k, n = share_close(cur_w, final_w, mask)
                oth_k, n2 = share_close(cur_w, other_w, mask)
                assert n == n2
                steps.append({"step": step, "own": own_k, "other": oth_k, "n": n})
            row["tables"][table] = steps
            say(f"part2 {seed} {table} n {n} step0 own {steps[0]['own']} other {steps[0]['other']}")
        part2.append(row)

    part3 = []
    for seed in SEEDS:
        add = np.load(T7 / f"add-{seed}.npz")
        sub_b = np.load(T7 / f"subB-{seed}.npz")
        sub_c = np.load(T7 / f"subC-{seed}.npz")
        row = {"seed": seed, "tables": {}}
        for table in ("E1", "E2"):
            add_w, add_r = best_waves(add[table])
            mask = add_r >= 0.70
            b_w, _ = best_waves(sub_b[table])
            c_w, _ = best_waves(sub_c[table])
            bk, n = share_close(b_w, add_w, mask)
            ck, n2 = share_close(c_w, add_w, mask)
            assert n == n2
            row["tables"][table] = {"keptB": bk, "keptC": ck, "n": n}
            say(f"part3 {seed} {table} B {bk}/{n} C {ck}/{n}")
        part3.append(row)

    def earlier(x, y):
        if x == y:
            return "tie"
        if x == "never":
            return "y"
        if y == "never":
            return "x"
        return "x" if SNAPS.index(x) < SNAPS.index(y) else "y"

    by = {(r["seed"], r["arm"]): r for r in runs}
    m1 = m2 = m3 = m4 = m5 = 0
    detail = []
    for seed in SEEDS:
        a, b, c, d = (by[(seed, arm)] for arm in "ABCD")
        b_before_c = earlier(b["N50"], c["N50"]) == "x"
        d_by_500 = d["N50"] != "never" and d["N50"] <= 500
        habit = (b["P"]["signflip"] - a["P"]["signflip"]) >= 0.10 * a["P"]["cards"]
        e1 = part2[seed - 401]["tables"]["E1"][0]
        own, other, n = e1["own"], e1["other"], e1["n"]
        there = n > 0 and own / n >= 0.20 and own >= 2 * other
        p3 = part3[seed - 401]["tables"]["E1"]
        keeps = p3["n"] > 0 and p3["keptB"] / p3["n"] >= 0.50 and p3["keptB"] >= 2 * p3["keptC"]
        m1 += b_before_c
        m2 += d_by_500
        m3 += habit
        m4 += there
        m5 += keeps
        detail.append({
            "seed": seed,
            "B_before_C": b_before_c,
            "D_by_500": d_by_500,
            "habit": habit,
            "there": there,
            "keeps": keeps,
            "N50": {arm: by[(seed, arm)]["N50"] for arm in "ABCD"},
        })
    marks = {
        "1": m1, "2": m2, "3": m3, "4": m4, "5": m5, "detail": detail,
    }
    say("marks " + json.dumps(marks))
    out = {
        "scales": {str(k): v for k, v in scales.items()},
        "armAmatches": len(mismatches) == 0,
        "mismatches": mismatches,
        "runs": runs,
        "part2": part2,
        "part3": part3,
        "marks": marks,
    }
    (HERE / "test7b-results.json").write_text(json.dumps(out, indent=2, default=conv))
    say("wrote results")


if __name__ == "__main__":
    main()
