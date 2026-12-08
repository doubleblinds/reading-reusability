"""count_out_of_step.py - reproduces the paper's "57 of 815 wave neurons out of step" (Section 7.1) with a saved script.

The count was made during the protected-learning experiment (Test 19) without a saved script. This script applies
Test 19's OWN definition - run_test19.unit_wave, imported unchanged - to the 128 neurons of each of the eight original
pilot adders (seeds 401-408, the FROZEN Test 16 adders):
  wave         : one frequency's wave fits BOTH of the neuron's table columns with R^2 >= 0.70
  out of step  : |sin(phase gap)| >= 0.5 at that frequency
Expected (paper): 815 wave neurons, 57 of them out of step. If the numbers differ, the paper must change, not this script.

Place this file in the same folder as run_test19.py (it needs that folder's sibling test6/ and test16_frozen/ folders,
exactly as run_test19.py does; the FROZEN files sit in test16_frozen/weights/). Usage: python count_out_of_step.py
Writes out_of_step_count.json next to itself and prints its own SHA-256 and run_test19.py's.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUN19_SHA = "55fac19bf9e9d70ddf1b1747fb28c8d0cd81d17ad3a4bdf4d1dee75041e93983"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    r19 = HERE / "run_test19.py"
    if not r19.exists() or sha(r19) != RUN19_SHA:
        print("STOP run_test19.py missing or not the version recorded in the paper"); sys.exit(2)
    sys.path.insert(0, str(HERE))
    import run_test19 as R                      # unchanged; its main() does not run on import
    print("count_out_of_step.py SHA-256", sha(__file__), "| run_test19.py SHA-256", sha(r19))
    rows, waves, out = {}, 0, 0
    for s in R.SEEDS:                           # 401-408
        z = np.load(R.T16 / "weights" / f"FROZEN-{s}.npz")   # Test 16 keeps its adders in weights/
        E1, E2 = z["E1"], z["E2"]
        info = [R.unit_wave(E1[:, u], E2[:, u]) for u in range(E1.shape[1])]
        w = sum(1 for i in info if i["wave"])
        o = sum(1 for i in info if i["wave"] and i["absSin"] >= 0.5)
        rows[str(s)] = {"neurons": E1.shape[1], "wave": w, "out_of_step": o}
        waves += w; out += o
        print(f"seed {s}: wave neurons {w}/{E1.shape[1]}, out of step {o}")
    print(f"TOTAL: {out} of {waves} wave neurons out of step (paper: 57 of 815)")
    p = HERE / "out_of_step_count.json"
    p.write_text(json.dumps({"script_sha256": sha(__file__), "run_test19_sha256": sha(r19), "per_seed": rows,
                             "wave_total": waves, "out_of_step_total": out, "paper": [57, 815]}, indent=1))
    print("wrote", p.name, sha(p))


if __name__ == "__main__":
    main()
