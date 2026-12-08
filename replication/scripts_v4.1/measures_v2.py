"""measures_v2.py - the paper's ORIGINAL competitor measures, for the replication test.

The original exploratory scripts were recovered from the handoff bundle on 2 Dec 2026 and match the hash prefixes
recorded in the paper: tables_match.py (ab0a22e2...) and where_lost.py (f57804f1...). The two formulas below are
copied line for line from them; only file paths and printing are removed. On the 46 Test 16b networks they give
exactly the original scripts' per-network values (difference 0.0) and Spearman 0.518 and 0.652.
  tables_alike : tables_match.py - mean over neurons of |r|, r = the correlation of the centred E1 and E2 columns
                 (denominator + 1e-12). Lower = predicted better.
  inside_gap   : where_lost.py "mirror_gap_ratio" - over the network's HELD pairs with two different numbers,
                 mean norm of H(a,b) - H(b,a), divided by the mean norm of H(i,j) - H(k,l) over 2,000 random cards
                 (rng = default_rng(0); i, j drawn first, then k, l), H(a,b) = (E1[a] + E2[b] + b)^2.
                 Higher = predicted better.
Weight-only: no subtraction labels and no board. The held pairs come from the network's own seeded split.
Needs Python 3 and NumPy; run_test16b_rep.py must sit next to this file (hash-checked; used for the split only).

Usage: python3 measures_v2.py <dir with adder_*.npz> <out.json>
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
T16B_REP_SHA = "d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_t():
    p = HERE / "run_test16b_rep.py"
    if not p.exists() or sha(p) != T16B_REP_SHA:
        print("STOP run_test16b_rep.py missing or hash mismatch"); sys.exit(2)
    spec = importlib.util.spec_from_file_location("run_test16b_rep", p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


T = load_t()


def tables_alike(A):
    e1 = A['E1'] - A['E1'].mean(0); e2 = A['E2'] - A['E2'].mean(0)
    r = (e1 * e2).sum(0) / (np.linalg.norm(e1, axis=0) * np.linalg.norm(e2, axis=0) + 1e-12)
    return float(np.mean(np.abs(r)))


def inside_gap(A, s):
    shown, held, _ = T.split_fraction(s, T.FRAC)
    H = lambda a, b: (A["E1"][a] + A["E2"][b] + A["b"]) ** 2
    hp = sorted({(min(a, b), max(a, b)) for a, b in held if a != b})
    a = np.array([p[0] for p in hp]); b = np.array([p[1] for p in hp])
    Hab, Hba = H(a, b), H(b, a); rng = np.random.default_rng(0)
    i, j = rng.integers(0, 28, (2, 2000)); k, l = rng.integers(0, 28, (2, 2000))
    gap_mirror = np.linalg.norm(Hab - Hba, axis=1).mean(); gap_rand = np.linalg.norm(H(i, j) - H(k, l), axis=1).mean()
    return float(gap_mirror / gap_rand)


def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(1)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    me = sha(__file__); print(f"measures_v2.py SHA-256 {me}")
    res = {}
    for f in sorted(src.glob("adder_*.npz")):
        A = dict(np.load(f)); s = int(f.stem.split("_")[1])
        res[str(s)] = {"tables_alike": tables_alike(A), "inside_gap": inside_gap(A, s), "adder_file_sha256": sha(f)}
    out.write_text(json.dumps({"script_sha256": me, "measures": res}, indent=1))
    print(f"wrote {len(res)} networks to {out}  SHA-256 {sha(out)}")


if __name__ == "__main__":
    main()
