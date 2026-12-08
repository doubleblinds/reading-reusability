"""Protocol step 7: second-machine retrain of one network (seed given), using the locked scripts unchanged."""
import sys, json, hashlib, platform
from pathlib import Path
import numpy as np
LOCK = Path("/home/claude/replication")
WANT = "d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4"
got = hashlib.sha256((LOCK / "run_test16b_rep.py").read_bytes()).hexdigest()
assert got == WANT, got
sys.path.insert(0, str(LOCK))
import run_test16b_rep as T
SRC = Path("/mnt/user-data/uploads/Downloads/replication/out_test16b_full")
s = int(sys.argv[1])
res = json.loads((SRC / "results.json").read_text())
shown, held, attempts = T.split_fraction(s, T.FRAC)
A = T.train_adder(s, shown)
Z = np.load(SRC / f"adder_{s}.npz")
out = {"seed": s, "python": platform.python_version(), "numpy": np.__version__, "split_attempts": attempts}
out["adder_max_abs_diff"] = {k: float(np.max(np.abs(A[k] - Z[k]))) for k in Z.files}
out["adder_exact"] = all(np.array_equal(A[k], Z[k]) for k in Z.files)
na, nb, ny = T.expand(held, "add"); r, n = T.right(A, na, nb, ny)
out["addition_held"] = [int(r), int(n)]
aa, bb, yy = T.expand(shown, "sub")
B = T.train_sub_board(A, aa, bb, yy, s)
sa, sb, sy = T.expand(held, "sub"); r2, n2 = T.right(B, sa, sb, sy)
orig = res["subtraction_held"][str(s)]
out["sub_held_retrain"] = [int(r2), int(n2)]
out["sub_held_original_fraction"] = orig
out["card_difference"] = int(r2) - round(orig * n2)
out["flag_over_3_cards"] = abs(out["card_difference"]) > 3
SB = np.load(SRC / f"subboard_{s}.npz")
out["board_max_abs_diff"] = {k: float(np.max(np.abs(B[k] - SB[k]))) for k in SB.files}
(Path(__file__).parent / f"retrain_{s}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
