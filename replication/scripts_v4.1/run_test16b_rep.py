"""Test 16b: reading reusability from the weights.

Protocol: "Test 16b: reading reusability from the weights" (Claude Docs, 17-18 Nov 2026).
Written by Claude Opus 5.5 for Grok to run unchanged.

Question: from a trained adder's number tables alone, before any further training, can we predict whether its
frozen tables can be reused to learn subtraction with a new answer board?

Recipe: Test 6's card layout and helpers, Test 7's adder training and Test 16's board training, copied verbatim
from run_test6.py, run_test7.py and run_test16.py (Grok's files, 17 Nov 2026).

Usage:
  python run_test16b.py selftest <test16_weights_dir> <test6_dir>   reproduce Test 16 on its 8 saved adders
  python run_test16b.py preflight <test16_weights_dir> <test6_dir>  train everything and run every check; prints
                                                                    no subtraction scores and no marks
  python run_test16b.py full <test16_weights_dir> <test6_dir>       same, then scores subtraction once, writes results
Every mode refuses to overwrite its output folder. Needs Python 3 and NumPy only.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# REPLICATION COPY of run_test16b.py v3 (SHA-256 b8133f92...): the ONLY change is this line,
# range(1601, 1649) -> range(2001, 2097), per the replication protocol of 2 Dec 2026.
ADDER_SEEDS = tuple(range(2001, 2097))          # 96 fresh adders (full run only)
DEV_SEEDS = tuple(range(2601, 2605))             # preflight uses these; it never touches the 48 evaluation seeds
FRAC = 0.75                                      # Test 6/7 split fraction
ADDER_STEPS = 20000                              # Test 7
BOARD_STEPS = 3000                               # Test 16
LR, WD = 0.005, 0.1                              # Test 6 adamw defaults, Test 16 LR/WD
INCLUDE_AT = 0.95                                # addition on the adder's held cards
MIN_INCLUDED = 24
PASS_AT = 0.90                                   # subtraction on held cards
READABLE_AT = 0.5
SHUFFLE_SEED = 77
TEST16_SEEDS = (401, 402, 403, 404, 405, 406, 407, 408)
TEST16_SEALED_COUNTS = {401: 4, 402: 0, 403: 1, 404: 3, 405: 1, 406: 0, 407: 0, 408: 2}
TEST16_RECORDED_NEW = {401: (197, 198), 402: (150, 197), 403: (180, 197), 404: (188, 193),
                       405: (188, 199), 406: (141, 197), 407: (101, 193), 408: (189, 197)}
REPRO_TOLERANCE = 3                              # cards; card-order rounding gives about +/-2 (see protocol)
BORDER_CARDS = 3                                 # a seed within 3 cards of the 90% line counts as borderline

# ---------------- Test 6 helpers, verbatim ------------------------------------------------------------------
PAIRS = [(a, b) for a in range(28) for b in range(a, 28)]
assert len(PAIRS) == 406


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
    grad = {"W": squared.T @ dout, "c": dout.sum(0), "E1": np.zeros_like(pack["E1"]),
            "E2": np.zeros_like(pack["E2"]), "b": None}
    dh = (dout @ pack["W"].T) * (2 * hidden)
    np.add.at(grad["E1"], aa, dh)
    np.add.at(grad["E2"], bb, dh)
    grad["b"] = dh.sum(0)
    loss = float(np.mean((out - target) ** 2))
    return loss, grad


def built(kind):
    E1 = np.zeros((28, 128)); E2 = np.zeros((28, 128)); W = np.zeros((128, 55))
    n = np.arange(28); d = np.arange(-27, 28); u = 0
    for k in range(1, 28):
        t = 2 * math.pi * k / 55
        for j in range(3):
            f = 2 * math.pi * j / 3
            E1[:, u] = np.cos(t * n + f)
            if kind == "sub":
                E2[:, u] = np.cos(-t * n + f); W[u, :] = np.cos(t * d + 2 * f)
            else:
                E2[:, u] = np.cos(t * n + f); W[u, :] = np.cos(t * np.arange(55) + 2 * f)
            u += 1
    return {"E1": E1, "E2": E2, "b": np.zeros(128), "W": W, "c": np.zeros(55)}


# ---------------- Test 7 adder training, verbatim in substance ------------------------------------------------
def train_adder(seed, shown):
    pack = init(np.random.default_rng(seed + 10007))             # Test 7 fresh_pack
    aa, bb, yy = expand(shown, "add")
    moment, vel = zeros_like(pack), zeros_like(pack)
    for step in range(ADDER_STEPS):
        _, grad = loss_grad(pack, aa, bb, yy)
        adamw(pack, grad, moment, vel, step + 1)
    return pack


# ---------------- Test 16 board training, verbatim in substance -----------------------------------------------
def adam16(params, grads, moment, vel, step, decay):
    c1, c2 = 1 - 0.9**step, 1 - 0.999**step
    for key in params:
        g = grads[key]
        moment[key] = 0.9 * moment[key] + 0.1 * g
        vel[key] = 0.999 * vel[key] + 0.001 * g * g
        params[key] -= LR * (moment[key] / c1) / (np.sqrt(vel[key] / c2) + 1e-8)
        if key in decay:
            params[key] -= LR * WD * params[key]


def readout_grads(E1, E2, b, W, c, aa, bb, yy):
    n = len(yy)
    hidden = E1[aa] + E2[bb] + b
    squared = hidden * hidden
    out = squared @ W + c
    target = np.zeros((n, 55)); target[np.arange(n), yy] = 1.0
    dout = (out - target) * (2.0 / (n * 55))
    return {"W": squared.T @ dout, "c": dout.sum(0)}


def train_sub_board(adder, aa, bb, yy, seed, open_body=False):
    rng = np.random.default_rng(seed + 50021)                    # Test 16: W_sub is the first draw
    W = rng.normal(0, 1 / math.sqrt(128), size=(128, 55)); c = np.zeros(55)
    E1, E2, b = adder["E1"].copy(), adder["E2"].copy(), adder["b"].copy()
    if open_body:
        params = {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}; decay = {"E1", "E2", "W"}
    else:
        params = {"W": W, "c": c}; decay = {"W"}
    moment = {k: np.zeros_like(v) for k, v in params.items()}
    vel = {k: np.zeros_like(v) for k, v in params.items()}
    for step in range(BOARD_STEPS):
        if open_body:
            _, grads = loss_grad({"E1": E1, "E2": E2, "b": b, "W": W, "c": c}, aa, bb, yy)
        else:
            grads = readout_grads(E1, E2, b, W, c, aa, bb, yy)
        adam16(params, grads, moment, vel, step + 1, decay)
    return {"E1": E1, "E2": E2, "b": b, "W": W, "c": c}


def right(pack, aa, bb, yy):
    out, _ = forward(pack, aa, bb)
    return int((out.argmax(1) == yy).sum()), int(len(yy))


# ---------------- the frozen readability measure (exactly as in the sealed Test 16 call) --------------------
def readability(E1, E2):
    E1 = E1 - E1.mean(0); E2 = E2 - E2.mean(0)
    F1 = np.fft.rfft(E1, axis=0)[1:14]; F2 = np.fft.rfft(E2, axis=0)[1:14]
    cross = np.abs(F1) * np.abs(F2)
    k = cross.argmax(0); u = np.arange(E1.shape[1])
    share = cross[k, u] / (cross.sum(0) + 1e-12)
    strong = share >= 0.5

    def read(keep, cancel):
        _, sv, Vt = np.linalg.svd(cancel)
        rank = int((sv > 1e-9 * sv.max()).sum())
        Nn = Vt[rank:].T
        if Nn.shape[1] == 0:
            return 0.0
        sv2 = np.linalg.svd(keep @ Nn, compute_uv=False)
        return float(sv2.min() / (np.linalg.norm(keep) / np.sqrt(2) + 1e-12)) if len(sv2) >= 2 else 0.0

    sub, add = {}, {}
    for f in range(13):
        idx = np.where(strong & (k == f))[0]
        if len(idx) < 1:
            continue
        r = cross[f, idx]; pa = np.angle(F1[f, idx]); pb = np.angle(F2[f, idx])
        S = np.vstack([r * np.cos(pa + pb), r * np.sin(pa + pb)])
        D = np.vstack([r * np.cos(pa - pb), r * np.sin(pa - pb)])
        sub[f + 1] = read(D, S)
        add[f + 1] = read(S, D)
    return {"strong_units": int(strong.sum()), "sub": sub, "add": add,
            "readable_count": int(sum(v >= READABLE_AT for v in sub.values())),
            "readability_score": float(sum(sub.values())), "add_readability_score": float(sum(add.values()))}


def predict_pass(rd):
    return rd["readable_count"] >= 1


# ---------------- statistics ------------------------------------------------------------------------------------
def ranks(x):
    x = np.asarray(x, float); order = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    return 0.0 if rx.std() == 0 or ry.std() == 0 else float(np.corrcoef(rx, ry)[0, 1])


# ---------------- bookkeeping ---------------------------------------------------------------------------------
class Log:
    def __init__(self, path):
        self.f = open(path, "w")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True); self.f.write(line + "\n"); self.f.flush()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def content_hash(pack):
    h = hashlib.sha256()
    for k in sorted(pack):
        h.update(k.encode()); h.update(np.ascontiguousarray(pack[k], dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def stop(log, msg):
    log("STOP " + msg)
    sys.exit(2)


def pairs_of(arr):
    return [(int(r[0]), int(r[1])) for r in arr]


# ---------------- run ------------------------------------------------------------------------------------------
def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("selftest", "preflight", "full"):
        print(__doc__); sys.exit(1)
    mode, t16dir, t6dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    out_dir = HERE / f"out_test16b_{mode}"
    if out_dir.exists():
        print(f"STOP {out_dir.name} already exists"); sys.exit(1)
    out_dir.mkdir()
    log = Log(out_dir / "log.txt")
    log("Test 16b", mode)
    log("script", sha_file(__file__))
    log("python", sys.version.split()[0], "| numpy", np.__version__)
    saved = {}

    def save(name, pack):
        np.savez(out_dir / f"{name}.npz", **pack); saved[name] = content_hash(pack)

    # code check: the readability measure reproduces the sealed Test 16 call
    t16 = {}
    for s in TEST16_SEEDS:
        z = np.load(t16dir / f"FROZEN-{s}.npz")
        t16[s] = {"E1": z["E1"], "E2": z["E2"], "b": z["b"], "W": z["W_add"], "c": z["c_add"]}
    got = {s: readability(t16[s]["E1"], t16[s]["E2"])["readable_count"] for s in TEST16_SEEDS}
    log("Test 16 code check, readable counts:", got)
    if got != TEST16_SEALED_COUNTS:
        stop(log, "readability does not reproduce the sealed Test 16 counts")
    hand = built("add")
    hand_rd = readability(hand["E1"], hand["E2"])
    log(f"C2 hand-built symmetric adder: readable count {hand_rd['readable_count']} "
        f"-> predicted {'PASS' if predict_pass(hand_rd) else 'FAIL'} (Test 16: 101/193, a fail)")

    # adders and their splits
    if mode == "selftest":
        seeds = list(TEST16_SEEDS); adders = t16; splits = {}
        for s in seeds:
            z6 = np.load(t6dir / f"weights-{s}.npz")
            splits[s] = (pairs_of(z6["shown"]), pairs_of(z6["held"]))
        log("SELFTEST on the 8 saved Test 16 adders with their Test 6 splits")
    else:
        adders, splits = {}, {}
        run_seeds = DEV_SEEDS if mode == "preflight" else ADDER_SEEDS
        log("adder seeds:", "development seeds (preflight)" if mode == "preflight" else "evaluation seeds", run_seeds)
        for s in run_seeds:
            shown, held, attempts = split_fraction(s, FRAC)
            splits[s] = (shown, held)
            adders[s] = train_adder(s, shown)
            save(f"adder_{s}", adders[s])
            na, nb, ny = expand(held, "add")
            r_, n_ = right(adders[s], na, nb, ny)
            log(f"adder {s}: split attempts {attempts}, addition on held cards {r_}/{n_}")
        add_held = {}
        for s in run_seeds:
            na, nb, ny = expand(splits[s][1], "add"); r_, n_ = right(adders[s], na, nb, ny); add_held[s] = r_ / n_
        seeds = [s for s in run_seeds if add_held[s] >= INCLUDE_AT]
        log(f"included (addition on held cards >= {INCLUDE_AT}): {len(seeds)} of {len(run_seeds)}: {seeds}")
        if mode == "full" and len(seeds) < MIN_INCLUDED:
            stop(log, f"fewer than {MIN_INCLUDED} adders qualify; reported as is, bar not lowered")
        if not seeds:
            stop(log, "no adder qualifies")

    # readability and predictions, written and hashed before any subtraction board exists
    rd = {s: readability(adders[s]["E1"], adders[s]["E2"]) for s in seeds}
    pred = {s: predict_pass(rd[s]) for s in seeds}
    pred_path = out_dir / "predictions.json"
    pred_path.write_text(json.dumps({str(s): {"predict_pass": pred[s], "readable_count": rd[s]["readable_count"],
                                              "readability_score": rd[s]["readability_score"]} for s in seeds}, indent=1))
    log("predictions written before any subtraction board:", pred_path.name, sha_file(pred_path))
    log(f"predicted fail: {sum(not v for v in pred.values())} of {len(seeds)}")

    # C1: shuffled b-table rows
    rr = np.random.default_rng(SHUFFLE_SEED)
    c1_full = {s: readability(adders[s]["E1"], adders[s]["E2"][rr.permutation(28)]) for s in seeds}
    c1 = {s: c1_full[s]["readable_count"] for s in seeds}

    # subtraction boards on frozen tables (Test 16 FROZEN), plus controls
    by_read = sorted(seeds, key=lambda x: (rd[x]["readability_score"], x))
    c3_seeds = set(by_read[:4] + by_read[-4:])        # chosen from readability alone, before any board
    log("C3 and C5 seeds (4 lowest and 4 highest readability):", sorted(c3_seeds))
    if mode == "preflight":
        # dry run of board training on one seed: check tables stay frozen; nothing saved, nothing scored
        s = seeds[0]; aa, bb, yy = expand(splits[s][0], "sub")
        P = train_sub_board(adders[s], aa, bb, yy, s)
        ok = all(np.array_equal(P[k], adders[s][k]) for k in ("E1", "E2", "b"))
        del P
        log(f"preflight board dry run on seed {s}: tables unchanged {ok}; board discarded, not saved, not scored")
        log("saved networks:", len(saved))
        for k in sorted(saved):
            log(f"  {k} {saved[k]}")
        log("preflight finished: no subtraction boards kept, no subtraction scores, no marks"); return
    boards, open_nets, random_layout, ceiling = {}, {}, {}, {}
    one_way, half_pairs = {}, {}
    for i, s in enumerate(seeds):
        shown, held = splits[s]
        aa, bb, yy = expand(shown, "sub")
        boards[s] = train_sub_board(adders[s], aa, bb, yy, s)
        for k in ("E1", "E2", "b"):
            if not np.array_equal(boards[s][k], adders[s][k]):
                stop(log, f"tables changed for seed {s}")
        save(f"subboard_{s}", {"W": boards[s]["W"], "c": boards[s]["c"]})
        if s in c3_seeds:
            open_nets[s] = train_sub_board(adders[s], aa, bb, yy, s, open_body=True)        # C3
            save(f"open_{s}", open_nets[s])
            # C5a: random ordered cards, same count; mirrors present only by chance; tested on the other cards
            cards = np.array([(a, b) for a in range(28) for b in range(28)])
            np.random.default_rng(s + 777).shuffle(cards)
            n = len(yy); tr, te = cards[:n], cards[n:]
            P = train_sub_board(adders[s], tr[:, 0], tr[:, 1], tr[:, 0] - tr[:, 1] + 27, s)
            have = {(int(a), int(b)) for a, b in tr}
            mirrors = sum(1 for a, b in have if a < b and (b, a) in have)
            random_layout[s] = (P, te, mirrors)
            # C5b and C5c: same count (one card per shown pair), tested on the adder's held pairs
            r5 = np.random.default_rng(s + 778)
            one = [(i_, j_) if r5.random() < 0.5 else (j_, i_) for i_, j_ in shown]          # one order of each pair
            oa = np.array([x for x, _ in one]); ob = np.array([y for _, y in one])
            one_way[s] = train_sub_board(adders[s], oa, ob, oa - ob + 27, s)
            target_n = len(one)                                    # C5c must use exactly as many cards as C5b
            order = [shown[k] for k in r5.permutation(len(shown))]
            off = [q for q in order if q[0] != q[1]]; diag = [q for q in order if q[0] == q[1]]
            half, total = [], 0
            for q in off:
                if total + 2 <= target_n:
                    half.append(q); total += 2
            for q in diag:
                if total < target_n:
                    half.append(q); total += 1
            ha_, hb_, hy_ = expand(half, "sub")                                                 # both orders of each chosen pair
            if len(hy_) != target_n:
                stop(log, f"C5b/C5c card counts differ for seed {s}: {target_n} vs {len(hy_)}")
            half_pairs[s] = train_sub_board(adders[s], ha_, hb_, hy_, s)
            save(f"c5a_{s}", {"W": random_layout[s][0]["W"], "c": random_layout[s][0]["c"]})
            save(f"c5b_{s}", {"W": one_way[s]["W"], "c": one_way[s]["c"]})
            save(f"c5c_{s}", {"W": half_pairs[s]["W"], "c": half_pairs[s]["c"]})
            log(f"C5 seed {s}: C5b {target_n} cards, C5c {len(hy_)} cards")
        # C4 ceiling: best least-squares board on all 784 cards (what the frozen tables can hold)
        A, B = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
        a_all, b_all = A.ravel(), B.ravel()
        X = np.hstack([(adders[s]["E1"][a_all] + adders[s]["E2"][b_all] + adders[s]["b"]) ** 2, np.ones((784, 1))])
        T = np.zeros((784, 55)); T[np.arange(784), a_all - b_all + 27] = 1
        sol = np.linalg.lstsq(X, T, rcond=None)[0]
        ceiling[s] = float(((X @ sol).argmax(1) == a_all - b_all + 27).mean())
    log("tables unchanged by frozen board training: True")
    log("saved networks:", len(saved))
    for k in sorted(saved):
        log(f"  {k} {saved[k]}")



    # ---- subtraction on held cards: scored once, here ----
    sub, add = {}, {}
    for s in seeds:
        shown, held = splits[s]
        na, nb, ny = expand(held, "sub"); r_, n_ = right(boards[s], na, nb, ny); sub[s] = r_ / n_
        sub[s, "n"] = (r_, n_)
        ha, hb, hy = expand(held, "add"); r2, n2 = right(adders[s], ha, hb, hy); add[s] = r2 / n2
    open_sub, open_add = {}, {}
    for s, P in open_nets.items():
        na, nb, ny = expand(splits[s][1], "sub"); r_, n_ = right(P, na, nb, ny); open_sub[s] = r_ / n_
        ha, hb, hy = expand(splits[s][1], "add")
        moved = {"E1": P["E1"], "E2": P["E2"], "b": P["b"], "W": adders[s]["W"], "c": adders[s]["c"]}
        open_add[s] = right(moved, ha, hb, hy)[0] / len(hy)                 # adder's own board on the moved tables
    rand_sub, rand_mirrors, one_sub, half_sub = {}, {}, {}, {}
    for s, (P, te, mirrors) in random_layout.items():
        r_, n_ = right(P, te[:, 0], te[:, 1], te[:, 0] - te[:, 1] + 27); rand_sub[s] = r_ / n_; rand_mirrors[s] = mirrors
    for s in one_way:
        na, nb, ny = expand(splits[s][1], "sub")
        one_sub[s] = right(one_way[s], na, nb, ny)[0] / len(ny)
        half_sub[s] = right(half_pairs[s], na, nb, ny)[0] / len(ny)
    passed = {s: sub[s] >= PASS_AT for s in seeds}
    correct = [pred[s] == passed[s] for s in seeds]
    real_pass = [s for s in seeds if passed[s]]; real_fail = [s for s in seeds if not passed[s]]
    hit_pass = float(np.mean([pred[s] for s in real_pass])) if real_pass else 0.0
    hit_fail = float(np.mean([not pred[s] for s in real_fail])) if real_fail else 0.0
    bal = (hit_pass + hit_fail) / 2
    ys = [sub[s] for s in seeds]
    rho = spearman([rd[s]["readability_score"] for s in seeds], ys)
    base = {"B1_addition_score": spearman([add[s] for s in seeds], ys),
            "B2_strong_units": spearman([rd[s]["strong_units"] for s in seeds], ys),
            "B3_add_readability": spearman([rd[s]["add_readability_score"] for s in seeds], ys)}
    pf = [sub[s] for s in seeds if not pred[s]]; pp = [sub[s] for s in seeds if pred[s]]
    marks = {"M1": float(np.mean(correct)) >= 0.80,
             "M2": len(real_pass) >= 4 and len(real_fail) >= 4 and bal >= 0.75,
             "M3": rho >= 0.5,
             "M4": all(rho > v for v in base.values()),
             "M5": len(pf) >= 3 and len(pp) >= 1 and (np.mean(pp) - np.mean(pf)) >= 0.10}
    rho_ceiling = spearman([rd[s]["readability_score"] for s in seeds], [ceiling[s] for s in seeds])
    for s in seeds:
        log(f"seed {s}: readable {rd[s]['readable_count']} score {rd[s]['readability_score']:.3f} "
            f"predict {'PASS' if pred[s] else 'FAIL'} | subtraction {sub[s, 'n'][0]}/{sub[s, 'n'][1]} "
            f"{'PASS' if passed[s] else 'FAIL'} | addition {add[s]:.3f} | least-squares all-cards {ceiling[s]:.3f} | shuffled {c1[s]}")
    log(f"accuracy {np.mean(correct):.3f}; balanced {bal:.3f} (real passes {len(real_pass)}, real fails {len(real_fail)})")
    log(f"Spearman readability vs subtraction {rho:.3f}; baselines {base}")
    log(f"Spearman readability vs least-squares fit on all cards (diagnostic, not a true ceiling) {rho_ceiling:.3f}")
    if pf and pp:
        log(f"mean subtraction: predicted pass {np.mean(pp):.3f}, predicted fail {np.mean(pf):.3f}")
    log("C3 open tables, subtraction:", {s: round(v, 3) for s, v in open_sub.items()})
    log("C3 open tables, addition afterwards with the adder's own board:", {s: round(v, 3) for s, v in open_add.items()})
    rho_c1 = spearman([c1_full[s]["readability_score"] for s in seeds], ys)
    log(f"C1 shuffled-wave readability score vs subtraction, Spearman {rho_c1:.3f} (should be near 0)")
    log("C5a random ordered cards (score, complete mirror pairs present):",
        {s: (round(v, 3), rand_mirrors[s]) for s, v in rand_sub.items()})
    log("C5b one order of each shown pair:", {s: round(v, 3) for s, v in one_sub.items()})
    log("C5c both orders of half the shown pairs (same card count as C5b):", {s: round(v, 3) for s, v in half_sub.items()})
    border = [s for s in seeds if abs(sub[s, "n"][0] - PASS_AT * sub[s, "n"][1]) <= BORDER_CARDS]
    log(f"borderline seeds (within {BORDER_CARDS} cards of 90%): {border}")
    if border:
        keep = [s for s in seeds if s not in border]
        acc_k = float(np.mean([pred[s] == passed[s] for s in keep])) if keep else float("nan")
        log(f"secondary, borderline seeds left out ({len(keep)} seeds): accuracy {acc_k:.3f}")
    if mode == "selftest":
        rep = {s: (sub[s, "n"], TEST16_RECORDED_NEW[s]) for s in seeds}
        ok = all(abs(sub[s, "n"][0] - TEST16_RECORDED_NEW[s][0]) <= REPRO_TOLERANCE and
                 sub[s, "n"][1] == TEST16_RECORDED_NEW[s][1] for s in seeds)
        log("selftest reproduction (ours, recorded):", rep)
        log(f"selftest reproduces Test 16 within {REPRO_TOLERANCE} cards: {ok}")
        if not ok:
            stop(log, "selftest does not reproduce Test 16")
    for m, v in marks.items():
        log(f"{m}: {'PASS' if v else 'FAIL'}")
    res = {"mode": mode, "script": sha_file(__file__), "seeds": seeds,
           "readability": {str(s): rd[s] for s in seeds}, "predict_pass": {str(s): pred[s] for s in seeds},
           "subtraction_held": {str(s): sub[s] for s in seeds}, "addition_held": {str(s): add[s] for s in seeds},
           "least_squares_all_cards": {str(s): ceiling[s] for s in seeds}, "shuffled_control_readable": {str(s): c1[s] for s in seeds},
           "open_tables": {str(s): v for s, v in open_sub.items()},
           "open_tables_addition_after": {str(s): v for s, v in open_add.items()}, "c1_spearman": rho_c1, "random_layout": {str(s): v for s, v in rand_sub.items()},
           "random_layout_mirror_pairs": {str(s): v for s, v in rand_mirrors.items()},
           "one_order_each_pair": {str(s): v for s, v in one_sub.items()},
           "both_orders_half_pairs": {str(s): v for s, v in half_sub.items()},
           "borderline": border, "c3_c5_seeds": sorted(c3_seeds),
           "accuracy": float(np.mean(correct)), "balanced_accuracy": bal, "spearman": rho,
           "spearman_ceiling": rho_ceiling, "baselines": base, "marks": marks,
           "hand_built_readable": hand_rd["readable_count"], "weights": saved}
    (out_dir / "results.json").write_text(json.dumps(res, indent=1, default=str))
    log("wrote results.json")


if __name__ == "__main__":
    main()
