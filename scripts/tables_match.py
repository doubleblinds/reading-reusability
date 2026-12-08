# Exploratory: per neuron, are the two input tables the same wave (+1) or the same wave flipped (-1)?
import numpy as np, json
from scipy.stats import spearmanr
O = '/home/claude/r16b/test16b_package/out_test16b_full'; res = json.load(open(O + '/results.json'))
out = []
for k in sorted(res["subtraction_held"]):
    A = np.load(f'{O}/adder_{k}.npz'); e1 = A['E1'] - A['E1'].mean(0); e2 = A['E2'] - A['E2'].mean(0)
    r = (e1 * e2).sum(0) / (np.linalg.norm(e1, axis=0) * np.linalg.norm(e2, axis=0) + 1e-12)
    out.append((int(k), res["subtraction_held"][k], float(np.mean(np.abs(r))), int((r > .95).sum()), int((r < -.95).sum())))
for o in out:
    if o[1] < .9 or o[0] in (1639, 1627, 1636, 1632): print(o[0], f"sub {o[1]:.3f}  mean|match| {o[2]:.3f}  same-wave {o[3]:3d}  flipped {o[4]:3d}")
print("mean|match| vs sub rho=%.3f" % spearmanr([o[2] for o in out], [o[1] for o in out])[0])
