"""Test 6. Built wave subtractor, then eight taught subtractors.

Choices written before the first run:
- 75% of 406 unordered pairs is 304.5. Take 305, the same rounding as the
  Test 2 student: floor(406 * 0.75 + 0.5). A 90% fallback would take 365.
- A split is a shuffle with numpy Generator(seed), kept only if every sum
  0..54 and every absolute difference 0..27 appears. Both orders are shown
  together. Same rejection method as Test 2, plus the difference rule.
- Weights use numpy Generator(seed + 10007), the Test 2 offset. Draw table
  one, then table two, then the output weights. Biases stay 0.
- Mean squared error is the mean of (score - one-hot)^2 over cards and the
  55 answers. Its gradient carries the factor 2/(cards * 55), as in Test 2.
- AdamW is the Test 2 update: bias-corrected Adam, then decoupled shrink
  lr * 0.1 on the two tables and the output weights, not the biases.
  Epsilon 1e-8. Float64.
- Argmax ties go to the lowest slot.
- The 600 speeds are linspace(0.02, pi, 600), both ends included.
- A column with no variation has R-squared 0, so a flat column is not kept.
- Order-gap draws use numpy Generator(20261010) on cards sorted by (a, b).
"""

import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PAIRS = [(a, b) for a in range(28) for b in range(a, 28)]
assert len(PAIRS) == 406
SPEEDS = np.linspace(0.02, math.pi, 600)
SEEDS = list(range(401, 409))
LOG = HERE / "session.txt"


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def expand(pairs, task):
    aa, bb, yy = [], [], []
    for i, j in pairs:
        for a, b in ((i, j),) if i == j else ((i, j), (j, i)):
            aa.append(a)
            bb.append(b)
            yy.append((a - b + 27) if task == "sub" else (a + b))
    return np.array(aa), np.array(bb), np.array(yy)


def split_fraction(seed, frac):
    rng = np.random.default_rng(seed)
    n_take = int(math.floor(len(PAIRS) * frac + 0.5))
    for attempt in range(1, 100001):
        bag = PAIRS[:]
        rng.shuffle(bag)
        shown = bag[:n_take]
        sums = {a + b for a, b in shown}
        diffs = {abs(a - b) for a, b in shown}
        if len(sums) == 55 and len(diffs) == 28:
            return shown, bag[n_take:], attempt
    raise RuntimeError("no split")


def init(rng):
    return {
        "E1": rng.normal(0, 1, size=(28, 128)),
        "E2": rng.normal(0, 1, size=(28, 128)),
        "b": np.zeros(128),
        "W": rng.normal(0, 1 / math.sqrt(128), size=(128, 55)),
        "c": np.zeros(55),
    }


def zeros_like(pack):
    return {k: np.zeros_like(v) for k, v in pack.items()}


def adamw(pack, grad, moment, vel, step, lr=0.005, wd=0.1):
    b1, b2, eps = 0.9, 0.999, 1e-8
    c1, c2 = 1 - b1**step, 1 - b2**step
    for k in pack:
        g = grad[k]
        moment[k] = b1 * moment[k] + (1 - b1) * g
        vel[k] = b2 * vel[k] + (1 - b2) * g * g
        pack[k] -= lr * (moment[k] / c1) / (np.sqrt(vel[k] / c2) + eps)
        if k in ("E1", "E2", "W") and wd:
            pack[k] -= lr * wd * pack[k]


def forward(pack, aa, bb):
    hidden = pack["E1"][aa] + pack["E2"][bb] + pack["b"]
    return (hidden * hidden) @ pack["W"] + pack["c"], hidden


def loss_grad(pack, aa, bb, yy):
    n = len(yy)
    target = np.zeros((n, 55))
    target[np.arange(n), yy] = 1.0
    out, hidden = forward(pack, aa, bb)
    scale = 2.0 / (n * 55)
    dout = (out - target) * scale
    squared = hidden * hidden
    grad = {
        "W": squared.T @ dout,
        "c": dout.sum(0),
        "E1": np.zeros_like(pack["E1"]),
        "E2": np.zeros_like(pack["E2"]),
        "b": None,
    }
    dh = (dout @ pack["W"].T) * (2 * hidden)
    np.add.at(grad["E1"], aa, dh)
    np.add.at(grad["E2"], bb, dh)
    grad["b"] = dh.sum(0)
    loss = float(np.mean((out - target) ** 2))
    return loss, grad


def built(kind):
    E1 = np.zeros((28, 128))
    E2 = np.zeros((28, 128))
    W = np.zeros((128, 55))
    n = np.arange(28)
    d = np.arange(-27, 28)
    u = 0
    for k in range(1, 28):
        t = 2 * math.pi * k / 55
        for j in range(3):
            f = 2 * math.pi * j / 3
            E1[:, u] = np.cos(t * n + f)
            if kind == "sub":
                E2[:, u] = np.cos(-t * n + f)
                W[u, :] = np.cos(t * d + 2 * f)
            else:
                E2[:, u] = np.cos(t * n + f)
                W[u, :] = np.cos(t * np.arange(55) + 2 * f)
            u += 1
    return {"E1": E1, "E2": E2, "b": np.zeros(128), "W": W, "c": np.zeros(55)}


def card_list(pairs):
    cards = []
    for a, b in pairs:
        cards.append((a, b))
        if a != b:
            cards.append((b, a))
    cards.sort()
    return cards


def denom_index(cards):
    eligible = []
    for i, (a, b) in enumerate(cards):
        for j in range(i + 1, len(cards)):
            c, d = cards[j]
            if (c, d) == (b, a):
                continue
            eligible.append((i, j))
    rng = np.random.default_rng(20261010)
    pick = rng.choice(len(eligible), size=2000, replace=False)
    return [eligible[int(k)] for k in pick]


def gaps(scores, cards, denom):
    idx = {card: i for i, card in enumerate(cards)}
    order, flip = [], []
    for (a, b), i in idx.items():
        if a >= b or (b, a) not in idx:
            continue
        u = scores[i]
        v = scores[idx[(b, a)]]
        order.append(np.linalg.norm(u - v))
        flip.append(np.linalg.norm(u - v[::-1]))
    base = [np.linalg.norm(scores[i] - scores[j]) for i, j in denom]
    return float(np.mean(order) / np.mean(base)), float(np.mean(flip) / np.mean(base))


def design(w, xs):
    return np.stack([np.ones(len(xs)), np.cos(w * xs), np.sin(w * xs)], 1)


DESIGNS = {w: design(w, np.arange(28.0)) for w in SPEEDS}
DESIGNS_D = {w: design(w, np.arange(-27.0, 28.0)) for w in SPEEDS}
DESIGNS_S = {w: design(w, np.arange(55.0)) for w in SPEEDS}


def ls_r2(col, X):
    coef, _, _, _ = np.linalg.lstsq(X, col, rcond=None)
    resid = col - X @ coef
    ss_res = float(resid @ resid)
    centered = col - col.mean()
    ss_tot = float(centered @ centered)
    r2 = 0.0 if ss_tot < 1e-18 else 1.0 - ss_res / ss_tot
    return coef, r2, ss_res


def amp_phase(coef):
    c1, c2 = float(coef[1]), float(coef[2])
    amp = math.hypot(c1, c2)
    phase = math.atan2(-c2, c1) if amp > 0 else 0.0
    return amp, phase


def best_column(col):
    best = None
    for w in SPEEDS:
        coef, r2, ss = ls_r2(col, DESIGNS[w])
        if best is None or ss < best[0]:
            best = (ss, w, coef, r2)
    return best[1], best[2], best[3]


def r4(pack, aa, bb, yy):
    E1 = pack["E1"].copy()
    E2 = pack["E2"].copy()
    L1 = pack["E1"].copy()
    L2 = pack["E2"].copy()
    n = np.arange(28.0)
    for src, wave, left in ((pack["E1"], E1, L1), (pack["E2"], E2, L2)):
        for u in range(128):
            w, coef, _ = best_column(src[:, u])
            X = DESIGNS[w]
            wave[:, u] = X @ coef
            left[:, u] = src[:, u] - coef[1] * np.cos(w * n) - coef[2] * np.sin(w * n)
    def hits(e1, e2):
        trial = dict(pack)
        trial["E1"], trial["E2"] = e1, e2
        out, _ = forward(trial, aa, bb)
        return int((out.argmax(1) == yy).sum()), len(yy)
    return hits(E1, E2), hits(L1, L2)


def r5(pack, task):
    designs = DESIGNS_D if task == "sub" else DESIGNS_S
    kept = []
    for u in range(128):
        c1 = pack["E1"][:, u]
        c2 = pack["E2"][:, u]
        if not np.any(c1) or not np.any(c2):
            continue
        best = None
        for w in SPEEDS:
            coef1, r1, _ = ls_r2(c1, DESIGNS[w])
            coef2, r2, _ = ls_r2(c2, DESIGNS[w])
            if best is None or (r1 + r2) > best[0]:
                best = (r1 + r2, w, coef1, r1, coef2, r2)
        _, w, coef1, r1, coef2, r2 = best
        if r1 < 0.70 or r2 < 0.70:
            continue
        out_coef, _, _ = ls_r2(pack["W"][u], designs[w])
        a1, p1 = amp_phase(coef1)
        a2, p2 = amp_phase(coef2)
        b, po = amp_phase(out_coef)
        kept.append((w, a1, p1, a2, p2, b, po))
    if not kept:
        return {"kept": 0, "DIFF": None, "SUM": None, "lengths": []}
    wt = np.array([a1 * a2 * b for _, a1, _, a2, _, b, _ in kept])
    if float(wt.sum()) == 0:
        diff = sum_ = None
    else:
        diff = float(np.sum(wt * [math.cos(po - (p1 - p2)) for _, _, p1, _, p2, _, po in kept]) / wt.sum())
        sum_ = float(np.sum(wt * [math.cos(po - (p1 + p2)) for _, _, p1, _, p2, _, po in kept]) / wt.sum())
    buckets = {}
    for w, *_ in kept:
        key = round(2 * math.pi / w, 1)
        buckets[key] = buckets.get(key, 0) + 1
    lengths = [{"length": k, "units": buckets[k]} for k in sorted(buckets)]
    return {"kept": len(kept), "DIFF": diff, "SUM": sum_, "lengths": lengths}


def score_built(kind):
    pack = built(kind)
    pairs = PAIRS
    aa, bb, yy = expand(pairs, kind)
    cards = card_list(pairs)
    assert len(cards) == 784
    denom = denom_index(cards)
    out, _ = forward(pack, aa, bb)
    said = out.argmax(1)
    order = [(a, b) for a, b in zip(aa, bb)]
    # scores in sorted-card order
    pos = {card: i for i, card in enumerate(order)}
    table = np.vstack([out[pos[card]] for card in cards])
    og, fg = gaps(table, cards, denom)
    right = int((said == yy).sum())
    reading = r5(pack, kind)
    return {
        "kind": kind,
        "right": right,
        "cards": 784,
        "orderGap": og,
        "flipGap": fg,
        "DIFF": reading["DIFF"],
        "SUM": reading["SUM"],
        "kept": reading["kept"],
        "lengths": reading["lengths"],
    }


def gauge(sub, add):
    fails = []
    if sub["right"] < 776:
        fails.append("sub right")
    if sub["flipGap"] > 0.05:
        fails.append("sub flip")
    if sub["orderGap"] < 0.50:
        fails.append("sub order")
    if sub["DIFF"] is None or sub["DIFF"] < 0.95:
        fails.append("sub DIFF")
    if sub["SUM"] is None or not (-0.20 <= sub["SUM"] <= 0.20):
        fails.append("sub SUM")
    if add["right"] < 776:
        fails.append("add right")
    if add["orderGap"] > 0.05:
        fails.append("add order")
    if add["SUM"] is None or add["SUM"] < 0.95:
        fails.append("add SUM")
    if add["DIFF"] is None or not (-0.20 <= add["DIFF"] <= 0.20):
        fails.append("add DIFF")
    return fails


def snapshot_steps():
    steps = [0]
    steps += list(range(250, 5001, 250))
    steps += list(range(6000, 20001, 1000))
    assert len(steps) == 36
    return steps


def train_one(seed, frac):
    shown, held, attempts = split_fraction(seed, frac)
    pack = init(np.random.default_rng(seed + 10007))
    moment, vel = zeros_like(pack), zeros_like(pack)
    aa, bb, yy = expand(shown, "sub")
    na, nb, ny = expand(held, "sub")
    new_cards = card_list(held)
    denom = denom_index(new_cards)
    want = set(snapshot_steps())
    rows = []
    t0 = time.time()
    for step in range(0, 20001):
        if step in want:
            sout, _ = forward(pack, aa, bb)
            nout, _ = forward(pack, na, nb)
            shown_right = int((sout.argmax(1) == yy).sum())
            new_right = int((nout.argmax(1) == ny).sum())
            pos = {(a, b): i for i, (a, b) in enumerate(zip(na, nb))}
            table = np.vstack([nout[pos[card]] for card in new_cards])
            og, fg = gaps(table, new_cards, denom)
            unequal = [(a, b) for a, b in new_cards if a != b]
            sign = 0
            for a, b in unequal:
                if int(nout[pos[(a, b)]].argmax()) == (b - a + 27):
                    sign += 1
            rows.append({
                "seed": seed,
                "step": step,
                "shownRight": shown_right,
                "shownN": len(yy),
                "newRight": new_right,
                "newN": len(ny),
                "orderGap": og,
                "flipGap": fg,
                "signflip": sign,
                "signCards": len(unequal),
            })
        if step == 20000:
            break
        loss, grad = loss_grad(pack, aa, bb, yy)
        adamw(pack, grad, moment, vel, step + 1)
        if step + 1 in (1, 1000, 5000, 20000) or (step + 1) % 5000 == 0:
            say(f"seed {seed} step {step + 1} loss {loss:.6f} {time.time() - t0:.0f}s")
    wave, left = r4(pack, na, nb, ny)
    offset = r5(pack, "sub")
    return {
        "seed": seed,
        "attempts": attempts,
        "shownPairs": len(shown),
        "heldPairs": len(held),
        "shown": [list(p) for p in shown],
        "held": [list(p) for p in held],
        "rows": rows,
        "wavesOnly": {"right": wave[0], "n": wave[1]},
        "leftoverOnly": {"right": left[0], "n": left[1]},
        "offset": offset,
        "pack": pack,
        "seconds": time.time() - t0,
    }


def line_of(row):
    return (
        f"{row['seed']} {row['step']} {row['shownRight']}/{row['shownN']} "
        f"{row['newRight']}/{row['newN']} ord {row['orderGap']:.4f} "
        f"flip {row['flipGap']:.4f} signflip {row['signflip']}/{row['signCards']}"
    )


def judge(runs):
    n50s = []
    detail = []
    learned = 0
    m2 = m3 = m4 = 0
    for run in runs:
        rows = run["rows"]
        by = {r["step"]: r for r in rows}
        n50 = next((r["step"] for r in rows if r["newRight"] / r["newN"] >= 0.50), None)
        f = next((r["step"] for r in rows if r["step"] >= 250 and r["flipGap"] <= 0.25), None)
        end = by[20000]
        wave = run["wavesOnly"]["right"] / run["wavesOnly"]["n"]
        left = run["leftoverOnly"]["right"] / run["leftoverOnly"]["n"]
        off = run["offset"]
        yes2 = yes3 = yes4 = False
        if n50 is not None:
            learned += 1
            yes2 = wave >= 0.80 and left <= 0.20
            yes3 = (
                off["kept"] >= 20
                and off["DIFF"] is not None
                and off["DIFF"] >= 0.70
                and off["SUM"] is not None
                and off["DIFF"] >= off["SUM"] + 0.40
            )
            if f is not None:
                steps = [r["step"] for r in rows]
                if steps.index(n50) - steps.index(f) >= 2:
                    window = [r for r in rows if f <= r["step"] <= n50]
                    yes4 = all(r["flipGap"] <= 0.25 for r in window)
        if yes2:
            m2 += 1
        if yes3:
            m3 += 1
        if yes4:
            m4 += 1
        n50s.append(n50)
        detail.append({
            "seed": run["seed"],
            "N50": n50 if n50 is not None else "never",
            "F": f if f is not None else "never",
            "yes2": yes2,
            "yes3": yes3,
            "yes4": yes4,
        })
    def mark(count):
        if learned < 6:
            return "too few starts learned to subtract"
        return "yes" if count >= 6 else "no"
    return {
        "learned": learned,
        "mark2": f"{mark(m2)}, {m2} of 8",
        "mark3": f"{mark(m3)}, {m3} of 8",
        "mark4": f"{mark(m4)}, {m4} of 8",
        "counts": {"m2": m2, "m3": m3, "m4": m4},
        "detail": detail,
    }


def main():
    LOG.write_text("")
    say("part 1")
    sub = score_built("sub")
    add = score_built("add")
    fails = gauge(sub, add)
    say("sub " + json.dumps({k: sub[k] for k in ("right", "orderGap", "flipGap", "DIFF", "SUM", "kept")}))
    say("add " + json.dumps({k: add[k] for k in ("right", "orderGap", "flipGap", "DIFF", "SUM", "kept")}))
    say("gauge " + ("PASS" if not fails else "FAIL " + ",".join(fails)))
    report = {"part1": {"sub": sub, "add": add, "fails": fails}}
    (HERE / "part1.json").write_text(json.dumps(report, indent=2))
    if fails:
        say("stopped before part 2")
        return
    say("part 2 frac 0.75")
    runs = []
    for seed in SEEDS:
        say(f"start {seed}")
        run = train_one(seed, 0.75)
        pack = run.pop("pack")
        np.savez(
            HERE / f"weights-{seed}.npz",
            E1=pack["E1"], E2=pack["E2"], b=pack["b"], W=pack["W"], c=pack["c"],
            shown=np.array(run["shown"]), held=np.array(run["held"]),
        )
        runs.append(run)
        say(f"done {seed} in {run['seconds']:.0f}s attempts {run['attempts']}")
    verdict = judge(runs)
    say("verdict " + json.dumps(verdict))
    lines = [line_of(r) for run in runs for r in run["rows"]]
    (HERE / "lines.txt").write_text("\n".join(lines) + "\n")
    # packs already saved; drop nothing else large
    (HERE / "test6-results.json").write_text(json.dumps({"part1": report["part1"], "runs": runs, "verdict": verdict}, indent=2))
    if verdict["learned"] < 6:
        say("fallback frac 0.90")
        runs90 = []
        for seed in SEEDS:
            say(f"start90 {seed}")
            run = train_one(seed, 0.90)
            pack = run.pop("pack")
            np.savez(
                HERE / f"weights90-{seed}.npz",
                E1=pack["E1"], E2=pack["E2"], b=pack["b"], W=pack["W"], c=pack["c"],
                shown=np.array(run["shown"]), held=np.array(run["held"]),
            )
            runs90.append(run)
        verdict90 = judge(runs90)
        say("verdict90 " + json.dumps(verdict90))
        lines90 = [line_of(r) for run in runs90 for r in run["rows"]]
        (HERE / "lines90.txt").write_text("\n".join(lines90) + "\n")
        blob = json.loads((HERE / "test6-results.json").read_text())
        blob["runs90"] = runs90
        blob["verdict90"] = verdict90
        (HERE / "test6-results.json").write_text(json.dumps(blob))


if __name__ == "__main__":
    main()
