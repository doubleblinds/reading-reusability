"""Test 6, second reading. No training. Does not write the Test 6 result files.

The R5 fit is the Test 6 fit: same 600 speeds, same keep rule, same phases.
Noise is one numpy Generator(20261012), table one, then table two, then the
output weights. A column of exact zeros is not kept, as in Test 6.
"""

import json
import math
from pathlib import Path

import numpy as np

import run_test6 as t6

HERE = Path(__file__).parent
LOG = HERE / "second-reading-log.txt"


def say(line):
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def units_of(pack, task):
    designs = t6.DESIGNS_D if task == "sub" else t6.DESIGNS_S
    out = []
    for u in range(128):
        c1 = pack["E1"][:, u]
        c2 = pack["E2"][:, u]
        if not np.any(c1) or not np.any(c2):
            out.append({"u": u, "kept": False})
            continue
        best = None
        for w in t6.SPEEDS:
            coef1, r1, _ = t6.ls_r2(c1, t6.DESIGNS[w])
            coef2, r2, _ = t6.ls_r2(c2, t6.DESIGNS[w])
            if best is None or (r1 + r2) > best[0]:
                best = (r1 + r2, float(w), coef1, r1, coef2, r2)
        _, w, coef1, r1, coef2, r2 = best
        if r1 < 0.70 or r2 < 0.70:
            out.append({"u": u, "kept": False, "r1": r1, "r2": r2})
            continue
        out_coef, rout, _ = t6.ls_r2(pack["W"][u], designs[w])
        _, p1 = t6.amp_phase(coef1)
        _, p2 = t6.amp_phase(coef2)
        _, po = t6.amp_phase(out_coef)
        g = math.cos(po - (p1 - p2))
        s = math.cos(po - (p1 + p2))
        length = 2 * math.pi / w
        on = g >= 0.80 and rout >= 0.50
        out.append({
            "u": u, "kept": True, "w": w, "length": length, "fast": length <= 28,
            "r1": r1, "r2": r2, "rout": rout, "g": g, "s": s, "on": on,
        })
    return out


def s1(rows, only=None):
    use = rows if only is None else [r for r in rows if r["u"] in only]
    kept = [r for r in use if r["kept"]]
    fast = [r for r in kept if r["fast"]]
    slow = [r for r in kept if not r["fast"]]

    def box(group):
        on = [r for r in group if r["on"]]
        high_s = [r for r in group if r["s"] >= 0.80]
        both = [r for r in group if r["on"] and r["s"] >= 0.80]
        neither = [r for r in group if (not r["on"]) and r["s"] < 0.80]
        return {
            "n": len(group),
            "on": len(on),
            "s": len(high_s),
            "both": len(both),
            "neither": len(neither),
        }

    return {
        "fast": box(fast),
        "slow": box(slow),
        "unkept": sum(1 for r in use if not r["kept"]),
        "on_all": sum(1 for r in kept if r["on"]),
    }


def new_right(pack, shown, held, live):
    aa, bb, yy = t6.expand(shown, "sub")
    na, nb, ny = t6.expand(held, "sub")
    shown_sq = (pack["E1"][aa] + pack["E2"][bb] + pack["b"]) ** 2
    mean_sq = shown_sq.mean(0)
    new_sq = (pack["E1"][na] + pack["E2"][nb] + pack["b"]) ** 2
    if live is not None:
        frozen = ~live
        new_sq[:, frozen] = mean_sq[frozen]
    said = new_sq @ pack["W"] + pack["c"]
    return int((said.argmax(1) == ny).sum()), int(len(ny))


def load_taught(seed):
    z = np.load(HERE / f"weights-{seed}.npz")
    pack = {k: z[k] for k in ("E1", "E2", "b", "W", "c")}
    shown = [tuple(int(x) for x in row) for row in z["shown"]]
    held = [tuple(int(x) for x in row) for row in z["held"]]
    return pack, shown, held


def main():
    LOG.write_text("")
    say("second reading, no training")
    sub = t6.built("sub")
    add = t6.built("add")
    sub_u = units_of(sub, "sub")
    add_u = units_of(add, "add")
    built_ids = set(range(81))
    sub_on = sum(1 for r in sub_u if r["u"] in built_ids and r.get("on"))
    add_s = sum(1 for r in add_u if r["u"] in built_ids and r["kept"] and r["s"] >= 0.80)
    add_on = sum(1 for r in add_u if r["u"] in built_ids and r.get("on"))
    rng = np.random.default_rng(20261012)
    noisy = {k: v.copy() for k, v in sub.items()}
    noisy["E1"] = noisy["E1"] + rng.normal(0, 0.05, noisy["E1"].shape)
    noisy["E2"] = noisy["E2"] + rng.normal(0, 0.05, noisy["E2"].shape)
    noisy["W"] = noisy["W"] + rng.normal(0, 0.05, noisy["W"].shape)
    noisy_u = units_of(noisy, "sub")
    noisy_on = sum(1 for r in noisy_u if r["u"] in built_ids and r.get("on"))
    say(f"built sub on-rule {sub_on}/81")
    say(f"built add s>=0.80 {add_s}/81 on-rule {add_on}/81")
    say(f"noisy sub on-rule {noisy_on}/81")

    saved = json.loads((HERE / "test6-results.json").read_text())
    expect = {}
    for run in saved["runs"]:
        end = run["rows"][-1]
        assert end["step"] == 20000
        expect[run["seed"]] = (end["newRight"], end["newN"])

    fails = []
    if sub_on < 77:
        fails.append(f"built sub on-rule {sub_on}")
    if add_s < 77:
        fails.append(f"built add s {add_s}")
    if add_on > 31:
        fails.append(f"built add on-rule {add_on}")
    if noisy_on < 70:
        fails.append(f"noisy on-rule {noisy_on}")

    taught = []
    for seed in range(401, 409):
        pack, shown, held = load_taught(seed)
        rows = units_of(pack, "sub")
        live = np.zeros(128, dtype=bool)
        for r in rows:
            if r.get("on"):
                live[r["u"]] = True
        c_right, c_n = new_right(pack, shown, held, None)
        want_r, want_n = expect[seed]
        say(f"seed {seed} S2c {c_right}/{c_n} test6 {want_r}/{want_n}")
        if (c_right, c_n) != (want_r, want_n):
            fails.append(f"S2c {seed} {c_right}/{c_n} != {want_r}/{want_n}")
        taught.append({
            "seed": seed, "rows": rows, "live": live, "pack": pack,
            "shown": shown, "held": held, "c": (c_right, c_n),
        })

    gauge = {
        "builtSubOn": sub_on,
        "builtAddS": add_s,
        "builtAddOn": add_on,
        "noisyOn": noisy_on,
        "s2c": [{"seed": t["seed"], "got": t["c"], "want": expect[t["seed"]]} for t in taught],
        "fails": fails,
    }
    say("gauge " + ("PASS" if not fails else "FAIL " + "; ".join(fails)))
    if fails:
        (HERE / "second-reading.json").write_text(json.dumps(gauge, indent=2))
        say("stopped")
        return

    report = {"gauge": gauge, "starts": []}
    for t in taught:
        counts = s1(t["rows"])
        a_right, a_n = new_right(t["pack"], t["shown"], t["held"], t["live"])
        b_right, b_n = new_right(t["pack"], t["shown"], t["held"], ~t["live"])
        fast_n = counts["fast"]["n"]
        fast_on = counts["fast"]["on"]
        share = None if fast_n == 0 else fast_on / fast_n
        mark_a = share is not None and share >= 0.80
        mark_b = a_right / a_n >= 0.80
        say(
            f"seed {t['seed']} fast {fast_on}/{fast_n} slow on {counts['slow']['on']}/{counts['slow']['n']} "
            f"S2 {a_right}/{a_n} {b_right}/{b_n} {t['c'][0]}/{t['c'][1]}"
        )
        report["starts"].append({
            "seed": t["seed"],
            "s1": counts,
            "s2": {"a": [a_right, a_n], "b": [b_right, b_n], "c": list(t["c"])},
            "markA": mark_a,
            "markB": mark_b,
            "fastShare": share,
        })
    nA = sum(1 for s in report["starts"] if s["markA"])
    nB = sum(1 for s in report["starts"] if s["markB"])
    report["marks"] = {"A": nA, "B": nB}
    report["s3"] = "not done: intermediate weight snapshots were not saved"
    say(f"marks A {nA} of 8, B {nB} of 8")
    say("S3 not done")
    (HERE / "second-reading.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
