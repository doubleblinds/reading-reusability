"""Test 7. Adding first, then subtracting. Same student as Test 6.

Choices written before the first run:
- Arm A is Test 6 Part 2. Not rerun. Splits are the saved 75% splits.
- Step-0 weights are rebuilt with numpy Generator(seed + 10007), the same
  draw order as Test 6: table one, table two, output weights.
- At the switch, Adam's two running averages are set back to zero. The
  bias-correction step count is not reset. It continues from 20,000, so the
  first subtracting update is Adam step 20,001. Nothing else is reset.
- The scrambled control uses numpy Generator(20261011 + seed).permutation(28),
  applied to the rows of both tables.
- If the peak sign-flip share is tied, the earliest snapshot is reported.
- An adder "reaches 0.50" if any of the four required adding snapshots
  (0, 250, 1,000, 20,000) has new-sum score at least 0.50.
"""

import json
import time
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test6"))
import run_test6 as t6

HERE = Path(__file__).parent
T6 = Path(__file__).resolve().parents[1] / "test6"
LOG = HERE / "session.txt"
SEEDS = list(range(401, 409))
ADD_STEPS = (0, 250, 1000, 20000)


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def pairs_of(arr):
    return [tuple(int(x) for x in row) for row in arr]


def load_split(seed):
    z = np.load(T6 / f"weights-{seed}.npz")
    return pairs_of(z["shown"]), pairs_of(z["held"])


def fresh_pack(seed):
    return t6.init(np.random.default_rng(seed + 10007))


def copy_pack(pack):
    return {k: v.copy() for k, v in pack.items()}


def line_of(arm, row):
    return (
        f"{arm} {row['seed']} {row['step']} {row['shownRight']}/{row['shownN']} "
        f"{row['newRight']}/{row['newN']} ord {row['orderGap']:.4f} "
        f"flip {row['flipGap']:.4f} signflip {row['signflip']}/{row['signCards']}"
    )


def prepare(shown, held, task):
    aa, bb, yy = t6.expand(shown, task)
    na, nb, ny = t6.expand(held, task)
    cards = t6.card_list(held)
    denom = t6.denom_index(cards)
    return aa, bb, yy, na, nb, ny, cards, denom


def read_now(pack, aa, bb, yy, na, nb, ny, cards, denom, task):
    sout, _ = t6.forward(pack, aa, bb)
    nout, _ = t6.forward(pack, na, nb)
    pos = {(a, b): i for i, (a, b) in enumerate(zip(na.tolist(), nb.tolist()))}
    table = np.vstack([nout[pos[card]] for card in cards])
    order, flip = t6.gaps(table, cards, denom)
    unequal = [(a, b) for a, b in cards if a != b]
    sign = 0
    if task == "sub":
        for a, b in unequal:
            if int(nout[pos[(a, b)]].argmax()) == (b - a + 27):
                sign += 1
    return {
        "shownRight": int((sout.argmax(1) == yy).sum()),
        "shownN": int(len(yy)),
        "newRight": int((nout.argmax(1) == ny).sum()),
        "newN": int(len(ny)),
        "orderGap": order,
        "flipGap": flip,
        "signflip": sign,
        "signCards": len(unequal),
    }


def run_phase(pack, shown, held, task, adam0, snaps, seed, arm):
    aa, bb, yy, na, nb, ny, cards, denom = prepare(shown, held, task)
    moment, vel = t6.zeros_like(pack), t6.zeros_like(pack)
    rows = []
    t0 = time.time()
    want = set(snaps)
    for step in range(0, 20001):
        if step in want:
            row = read_now(pack, aa, bb, yy, na, nb, ny, cards, denom, task)
            row["seed"] = seed
            row["step"] = step
            row["arm"] = arm
            rows.append(row)
        if step == 20000:
            break
        _, grad = t6.loss_grad(pack, aa, bb, yy)
        t6.adamw(pack, grad, moment, vel, adam0 + step + 1)
        done = step + 1
        if done in (1, 5000, 10000, 15000, 20000):
            say(f"{arm} seed {seed} {task} step {done} {time.time() - t0:.0f}s")
    return rows


def peak(rows):
    best = None
    for row in rows:
        share = row["signflip"] / row["signCards"]
        if best is None or share > best[0]:
            best = (share, row["step"], row["signflip"], row["signCards"])
    return {"share": best[0], "step": best[1], "signflip": best[2], "cards": best[3]}


def n50_of(rows):
    for row in rows:
        if row["newRight"] / row["newN"] >= 0.50:
            return row["step"]
    return None


def train_adding(seed, shown, held):
    pack = fresh_pack(seed)
    rows = run_phase(pack, shown, held, "add", 0, ADD_STEPS, seed, "Badd")
    offset = t6.r5(pack, "add")
    reached = any(r["newRight"] / r["newN"] >= 0.50 for r in rows)
    return pack, {
        "seed": seed,
        "rows": rows,
        "offset": offset,
        "reached": reached,
    }


def end_bits(rows, wave, left, offset):
    end = rows[-1]
    return {
        "shownRight": end["shownRight"],
        "shownN": end["shownN"],
        "newRight": end["newRight"],
        "newN": end["newN"],
        "N50": n50_of(rows) if n50_of(rows) is not None else "never",
        "P": peak(rows),
        "wavesOnly": {"right": wave[0], "n": wave[1]},
        "leftoverOnly": {"right": left[0], "n": left[1]},
        "kept": offset["kept"],
        "DIFF": offset["DIFF"],
        "SUM": offset["SUM"],
    }


def train_subtract(pack, shown, held, seed, arm):
    rows = run_phase(pack, shown, held, "sub", 20000, t6.snapshot_steps(), seed, arm)
    na, nb, ny = t6.expand(held, "sub")
    wave, left = t6.r4(pack, na, nb, ny)
    offset = t6.r5(pack, "sub")
    return rows, end_bits(rows, wave, left, offset), pack


def arm_a():
    blob = json.loads((T6 / "test6-results.json").read_text())
    out = []
    for run in blob["runs"]:
        rows = run["rows"]
        out.append({
            "seed": run["seed"],
            "N50": n50_of(rows) if n50_of(rows) is not None else "never",
            "P": peak(rows),
            "shownRight": rows[-1]["shownRight"],
            "shownN": rows[-1]["shownN"],
            "newRight": rows[-1]["newRight"],
            "newN": rows[-1]["newN"],
        })
    return out


def snap_index(step):
    if step == "never":
        return 10**9
    return t6.snapshot_steps().index(step)


def judge(a_rows, b_rows, c_rows):
    helps = hurts = carry = habit = 0
    detail = []
    for a, b, c in zip(a_rows, b_rows, c_rows):
        assert a["seed"] == b["seed"] == c["seed"]
        ia, ib, ic = snap_index(a["N50"]), snap_index(b["N50"]), snap_index(c["N50"])
        b_earlier_a = ib < ia
        b_later_a = ib > ia
        b_earlier_c = ib < ic
        if b_earlier_a:
            helps += 1
        if b_later_a:
            hurts += 1
        if b_earlier_c:
            carry += 1
        gap = b["P"]["signflip"] - a["P"]["signflip"]
        habit_yes = gap >= 0.10 * a["P"]["cards"]
        if habit_yes:
            habit += 1
        detail.append({
            "seed": a["seed"],
            "B_earlier_than_A": b_earlier_a,
            "B_later_than_A": b_later_a,
            "B_earlier_than_C": b_earlier_c,
            "habit": habit_yes,
            "Pgap": gap / a["P"]["cards"],
        })
    if helps >= 6:
        mark1 = f"adding first helps, {helps} of 8"
    elif hurts >= 6:
        mark1 = f"adding first hurts, {hurts} of 8"
    else:
        mark1 = f"no difference shown, earlier {helps} of 8, later {hurts} of 8"
    mark2 = f"{'yes' if carry >= 6 else 'no'}, {carry} of 8"
    mark3 = f"{'yes' if habit >= 6 else 'no'}, {habit} of 8"
    return {"mark1": mark1, "mark2": mark2, "mark3": mark3, "detail": detail}


def dump(name, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))
    (HERE / name).write_text(json.dumps(obj, indent=2, default=conv))


def main():
    if not LOG.exists():
        LOG.write_text("")
    say("test 7 start")
    splits = {}
    saved = json.loads((T6 / "test6-results.json").read_text())
    for run in saved["runs"]:
        seed = run["seed"]
        shown, held = load_split(seed)
        assert shown == [tuple(p) for p in run["shown"]]
        assert held == [tuple(p) for p in run["held"]]
        splits[seed] = (shown, held)
        say(f"split {seed} shown {len(shown)} held {len(held)}")

    add_path = HERE / "adding.json"
    if add_path.exists():
        say("loading saved adding phase")
        adding = json.loads(add_path.read_text())
        packs = {}
        for seed in SEEDS:
            z = np.load(HERE / f"add-{seed}.npz")
            packs[seed] = {k: z[k] for k in ("E1", "E2", "b", "W", "c")}
    else:
        adding = []
        packs = {}
        for seed in SEEDS:
            say(f"adding {seed}")
            shown, held = splits[seed]
            pack, info = train_adding(seed, shown, held)
            packs[seed] = pack
            adding.append(info)
            np.savez(HERE / f"add-{seed}.npz", **pack)
            say(f"adding {seed} reached {info['reached']} new {info['rows'][-1]['newRight']}/{info['rows'][-1]['newN']}")
        dump("adding.json", adding)

    n_ok = sum(1 for a in adding if a["reached"])
    say(f"adders at 0.50: {n_ok} of 8")
    if n_ok < 6:
        say("too few adders learned to add")
        dump("test7-results.json", {"adding": adding, "precondition": "not met"})
        return

    lines = []
    b_summ, c_summ = [], []
    for seed in SEEDS:
        shown, held = splits[seed]
        say(f"subtract B {seed}")
        bpack = copy_pack(packs[seed])
        brows, bbits, bpack = train_subtract(bpack, shown, held, seed, "B")
        np.savez(HERE / f"subB-{seed}.npz", **{k: bpack[k] for k in ("E1", "E2", "b", "W", "c")})
        bbits["seed"] = seed
        bbits["rows"] = brows
        b_summ.append(bbits)
        lines.extend(line_of("B", r) for r in brows)

        say(f"scramble C {seed}")
        rng = np.random.default_rng(20261011 + seed)
        perm = rng.permutation(28)
        cpack = copy_pack(packs[seed])
        cpack["E1"] = cpack["E1"][perm]
        cpack["E2"] = cpack["E2"][perm]
        before = read_now(*((cpack,) + prepare(shown, held, "add")[:8]), "add")
        say(f"after shuffle {seed} new {before['newRight']}/{before['newN']} ord {before['orderGap']:.4f}")
        crows, cbits, cpack = train_subtract(cpack, shown, held, seed, "C")
        np.savez(
            HERE / f"subC-{seed}.npz",
            perm=perm,
            **{k: cpack[k] for k in ("E1", "E2", "b", "W", "c")},
        )
        cbits["seed"] = seed
        cbits["rows"] = crows
        cbits["afterShuffle"] = before
        c_summ.append(cbits)
        lines.extend(line_of("C", r) for r in crows)
        dump("partial.json", {"B": [{k: v for k, v in b.items() if k != "rows"} | {"nRows": len(b["rows"])} for b in b_summ]})

    (HERE / "lines.txt").write_text("\n".join(lines) + "\n")
    a_summ = arm_a()
    verdict = judge(a_summ, b_summ, c_summ)
    say("verdict " + json.dumps(verdict))
    dump("test7-results.json", {
        "precondition": "met",
        "adding": adding,
        "A": a_summ,
        "B": b_summ,
        "C": c_summ,
        "verdict": verdict,
    })


if __name__ == "__main__":
    main()
