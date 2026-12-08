# Replication record after the lock (names removed)

The protocol was locked on 2026-12-03 at 04:01 UTC (SHA-256 `529a2088af22b75ae86a53ece18131b14bd7d36ecdb4d909a88f7accb2276ded`).
Everything below was added afterwards, as dated deviations, amendments and results. Nothing above the lock was edited.

## Deviations 1–3: the planned machine could not finish a run

Grok's environment killed long-running jobs after about 10–20 minutes, and the protocol allows no resume.
- **Deviation 1 (2026-12-03):** the first attempt stopped after 10 adders (2001–2010). An earlier restart had fixed a folder path.
- **Deviation 2 (2026-12-03):** the second attempt stopped after 4 adders.
- **Deviation 3 (2026-12-05):** the third attempt stopped after 7 adders.

All three folders were kept and checked. The scripts match the v4.1 hashes. No log contains a seal line, and no
`measures.json`, `predictions.json` or subtraction board exists, so no attempt produced anything past the seal.
For adders 2001–2010, the logged split attempts and held-addition counts are identical to those of the completed run.

## Amendments 1–2: where the run was done

- **Amendment 1 (2026-12-03):** the run moves to the author's Windows laptop, with the same v4.1 scripts unchanged and
  hash-checked and the original Test 16 input files. The line "marks are judged on Grok's run" now reads "on this run".
- **Amendment 2 (2026-12-06):** Claude started the run on that laptop through the Claude desktop app, with the author's
  approval. It copied the locked scripts and the FROZEN-401..408 inputs into the run folder, checked every hash, and
  started `RUN_ALL.bat` (SHA-256 `c873ec8e080f5c48e09acd588be32d36bd3779fe42505aa8cd19a4cfb63eabb0`).
  That file runs the four RUN_ORDER steps in order with one thread each and saves every step's output. No script was changed.
- **Environment:** Windows, Python 3.14.6, NumPy 2.4.6. Started 2026-12-06 16:36 (UTC−5), finished 23:57.
- **Code check:** the eight FROZEN inputs reproduced the sealed Test 16 readable counts {401: 4, 402: 0, 403: 1, 404: 3, 405: 1, 406: 0, 407: 0, 408: 2}.

## Seal record

- measures sealed before any subtraction board: `measures.json` `4fcc5704a649c4f34e5129fedff6090099a53d020ffb12959fbd3e29b196d3a8` (96 adders), log line 104
- predictions written before any subtraction board: `predictions.json` `b5802a40c984ffc307509b97cdaace517d38c591cb4640522f17a049b5320cf9`, log line 105
- tables unchanged by frozen board training: True, log line 116, after both seal lines as required
- Both seal lines were posted to the team when they appeared and before any result was read.

## Results (scorer SHA-256 `50470d69…`, the locked version; `scores.json` `b2528daef9e4df83a48a852e467a0787b5e4441f7e061e5c61506619babd67fb`)

95 of 96 adders were included (2072: 181/191 addition). There were 30 patients and 10 harm-check networks, and
1,200 saved files were authenticated. The run is not underpowered.

| Mark | Result | Number |
| --- | --- | --- |
| R1 | PASS | 30 of 30 patients pass both bars under the fix |
| R2 | PASS | mean gain 0.224; exact signed-rank p = 1.9e-9; all 30 gains positive |
| R3 | PASS | fix 0.991 vs same direction 0.756 (+0.235) and noise 0.555 (+0.436) |
| R4 | PASS | worst addition loss 0.015 |
| R5 | PASS | mirror pairs 4,853 → 10 |
| P1 | PASS | Spearman(readability, screening subtraction) = 0.685 |
| P2 | PASS | 0.685 vs tables-alike 0.452; difference interval [0.118, 0.356] |
| P3 | PASS | 0.685 vs inside gap 0.529; difference interval [0.050, 0.273] |
| P4 | FAIL | balanced accuracy 0.701 (bar 0.75) |

The repair is confirmed (R1, R2 and R3 all pass). Other arm means: uniform 0.943, random signs 0.987, no edit 0.767.
Harm check: 0 of 10 passing networks fell below 0.95 addition. Patients passing with no edit on fresh boards: 3.
Combined-rank extra (not a mark): 0.622. Its difference from readability is [−0.129, 0.001], so it is no better.

Sealed calls, scored: Grok 8/9, Claude 7/9, the author 6/9, GPT-6 5/9 (GPT-6 saw the author's calls first).

## Audit 1 (GPT-6, 2026-12-07)

GPT-6 checked the results ZIP `dd32d4b9…`, with scripts byte-identical to v4.1, and reproduced every mark and number
from the saved arrays. One finding concerns the scorer itself. On Linux, with Python 3.13.5 and NumPy 2.3.5, the
unmodified scorer stops at `body_fix_2004.npz`, because it demands an exact match between saved and recomputed edited
tables. Across 320 edited arrays, the largest difference was 3.3e-16. GPT-6 kept that stop on record, then ran a
diagnostic copy that allows 1e-12 in this one check, for edited E1/E2 only, with every other check exact.
The copy reproduced every number.

## Audit 2 (Grok, 2026-12-07, blind to Audit 1)

Grok checked the same ZIP and confirmed the seal lines, their order and file hashes, the script hashes, and the nine
marks in `scores.json`. Grok read the saved scores and did not re-run the scorer. Both audits agree on all nine marks.

## Step 7: second-machine retrain (2026-12-07)

Ten included networks were drawn with `default_rng(20261202).choice(sorted included, 10, replace=False)`:
2007, 2011, 2015, 2016, 2033, 2036, 2047, 2063, 2077, 2084. Each was retrained from scratch on Linux (Python 3.13.18,
NumPy 2.5.3) with the locked script; see `step7_second_machine/`. The weights were not bit-identical (largest table
difference 0.20). Held screening subtraction differed by +5, +5, 0, +1, 0, 0, 0, −4, −1 and 0 cards, so three networks
are flagged (2007, 2011, 2063). Pass/fail agreed for 9 of 10. Seed 2011 moved from 0.899 to 0.924, which is why
patients were scored on fresh boards rather than on the screening board.
