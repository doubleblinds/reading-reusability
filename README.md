# Code and data for "Reading Reusability from Weights" (anonymous submission)

Everything here is the exact material the paper's numbers come from. Scripts are **unchanged**: their SHA-256
hashes match those recorded in the paper's appendix, so they still contain the absolute paths of the machine
they ran on (`/home/claude/...`). Edit the path constants listed below to point at the folders in this archive.

## Requirements
Python 3, NumPy. The Section 7 analysis scripts and `extra_checks.py` also need SciPy.

## Contents
| Folder | What |
| --- | --- |
| `scripts/` | All scripts cited in the paper, unchanged, plus `count_out_of_step.py` (new; see below) |
| `results/` | Saved result files and logs of the prospective test, the repair experiment and the Section 6 analyses |
| `data/test16b_out/` | The 48 prospective-test adders (`adder_*.npz`), their screening boards (`subboard_*.npz`), `predictions.json`, `results.json`, `log.txt` |
| `data/test16d_out/` | The repair experiment's saved networks, boards and results (71 runs from 18 starting networks) |
| `data/grok_originals/` | The original pilot-era folders the scripts read: `test6/` (Test 6 adders and splits), `test7/`, `test7b/`, `test16_frozen/` (pilot adders FROZEN-401..408 in `weights/`, `run_test16.py`) and `test19_mix/` (protected-learning experiment outputs) |
| `replication/` | The prospective replication (Sec. 9): locked scripts, redacted protocol and sealed calls, the full run output, step 7 and the record; see its README |

## Which script reproduces what
| Paper | Script | Hash prefix |
| --- | --- | --- |
| Prospective test (Sec. 6) | `run_test16b.py` | b8133f92 |
| Repair experiment (Sec. 8) | `run_test16d.py` | 84b5cbb4 |
| Protected-learning experiment (Sec. 8.1) | `run_test19.py` | 55fac19b |
| Mirror pairs, inside gap, direction probe (Sec. 7) | `mirror_pairs.py`, `where_lost.py` | 7a6256e2, f57804f1 |
| Tables-alike (Sec. 9, Sec. 11) | `tables_match.py` | ab0a22e2 |
| One-number terms, seed-1639 knockouts (Sec. 7) | `split_parts.py`, `knockout.py`, `ablate.py` | 41bfe667, aa76e3b7, 3cfe75ea |
| Post-review checks (App. A) | `grok_review_checks.py`, `extra_checks.py` | 5775e721, 1e4b9f33 |
| 57 of 815 out-of-step neurons (Sec. 8.1) | `count_out_of_step.py` (run it from `data/grok_originals/test19_mix/`) | new |
| One-off figures (App. A): bootstrap and Wilson intervals, exact paired test, 364/387 split, seed 1639 training-average knockout, retrained addition boards of 1642 and 1644, C4's 0.80 | `one_off_checks.py` (paths already relative) | new |
| Prospective replication (Sec. 9) | `replication/scripts_v4.1/` | see `replication/README_REPLICATION.md` |

## Path constants to edit
| Script | Constant(s) | Point to |
| --- | --- | --- |
| `tables_match.py` | `O` | `data/test16b_out` |
| `mirror_pairs.py`, `knockout.py`, `where_lost.py`, `split_parts.py`, `ablate.py` | `OUT`; the `sys.path` entry `/home/claude/t16b` | `data/test16b_out`; `scripts/` |
| `where_lost.py`, `split_parts.py`, `ablate.py` | the output JSON path under `/home/claude/x1639/` | any writable folder |
| `grok_review_checks.py` | `O16`, `O16D`; the `sys.path` entries `/home/claude/t16b`, `/home/claude/t16d` | `data/test16b_out`, `data/test16d_out`; `scripts/` |

## Checked outputs
`scripts/one_off_checks.json` and `data/grok_originals/test19_mix/out_of_step_count.json` are the outputs of the two new scripts, run on these files; every figure matches the paper.
