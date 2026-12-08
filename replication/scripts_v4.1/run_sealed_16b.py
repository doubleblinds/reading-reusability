"""run_sealed_16b.py - runs run_test16b_rep.py UNCHANGED, and seals the competitor measures before any board.

Why (GPT-6 review B1, 2 Dec 2026): the protocol requires all four weight-only measures to be computed and hashed
before any subtraction board is trained. run_test16b_rep.py trains the adders, writes predictions.json, then trains
the boards, all in one run, and must stay byte-identical to its frozen copy. So this wrapper imports it (hash-checked)
and adds one side effect at one moment: when the last adder has been trained and saved, and before predictions.json
is written, it computes tables-alike and inside gap (measures_v2.py, hash-checked) for every saved adder, writes
measures.json into the run folder, and writes "measures sealed before any subtraction board" with the file's
SHA-256 into the run's own log.txt, through the run's own logger, so the order is on record.
Nothing in run_test16b_rep.py's computation changes: the hook only returns predict_pass's own answer.
v4.1 (GPT-6 v4 review): measures.json also records the strong-neuron count (old baseline B2), so all four
protocol measures are in the two sealed files (readability in predictions.json, the other three in measures.json).

Usage (same arguments as run_test16b_rep.py):
  python run_sealed_16b.py full <test16_weights_dir> <test6_dir>
  python run_sealed_16b.py preflight <test16_weights_dir> <test6_dir>
run_test16b_rep.py and measures_v2.py must sit next to this file. Needs Python 3 and NumPy.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIN = {"run_test16b_rep.py": "d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4",
       "measures_v2.py": "68875aeadc269a4e8f47916700d4e7900f13242f7808461af5feec60a677e472"}
SEAL_LINE = "measures sealed before any subtraction board:"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(name):
    p = HERE / name
    if not p.exists() or sha(p) != PIN[name]:
        print(f"STOP {name} missing or hash mismatch"); sys.exit(2)
    spec = importlib.util.spec_from_file_location(name[:-3], p)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


T = load("run_test16b_rep.py")
M = load("measures_v2.py")
STATE = {"log": None, "done": False}
_orig_predict_pass = T.predict_pass
_OrigLog = T.Log


class SealLog(_OrigLog):
    """The run's own logger, remembered so the seal line lands in log.txt in true order."""
    def __init__(self, path):
        super().__init__(path); STATE["log"] = self; STATE["dir"] = Path(path).parent


def seal(out_dir, seeds):
    res = {}
    for s in seeds:
        f = out_dir / f"adder_{s}.npz"
        z = T.np.load(f); A = {k: z[k] for k in z.files}
        res[str(s)] = {"tables_alike": M.tables_alike(A), "inside_gap": M.inside_gap(A, s),
                       "strong_units": int(T.readability(A["E1"], A["E2"])["strong_units"]),   # old baseline B2 (v4.1)
                       "adder_file_sha256": sha(f), "adder_content_hash": T.content_hash(
                           {k: A[k] for k in ("E1", "E2", "b", "W", "c")})}
    p = out_dir / "measures.json"
    p.write_text(json.dumps({"script_sha256": PIN["measures_v2.py"], "wrapper_sha256": sha(__file__),
                             "measures": res}, indent=1))
    STATE["log"](SEAL_LINE, p.name, sha(p), f"({len(res)} adders)")


def hooked_predict_pass(rd):
    if not STATE["done"] and STATE["log"] is not None:
        mode = sys.argv[1]
        seeds = T.DEV_SEEDS if mode == "preflight" else T.ADDER_SEEDS
        out_dir = STATE["dir"]
        if mode in ("full", "preflight") and all((out_dir / f"adder_{s}.npz").exists() for s in seeds):
            seal(out_dir, seeds); STATE["done"] = True
    return _orig_predict_pass(rd)


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("preflight", "full"):
        print(__doc__); sys.exit(1)
    print(f"run_sealed_16b.py SHA-256 {sha(__file__)}")
    T.Log = SealLog
    T.predict_pass = hooked_predict_pass
    T.main()
    if not STATE["done"]:
        print("STOP the measures were never sealed; treat this run as invalid"); sys.exit(2)


if __name__ == "__main__":
    main()
