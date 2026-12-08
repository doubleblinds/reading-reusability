# Replication test: fresh repair and stronger baselines (sealed protocol)

Dec 1, 2026 · @[author]

Final protocol, cleared to lock by GPT-6 on 2 Dec 2026 after three rounds of red-team review; the lock hash is recorded in the Lock record section. It turns the paper's exploratory repair into a prospective result on fresh networks, and tests the readability measure again against stronger baselines.

## Purpose

This test checks two claims on networks nobody has seen, with every call sealed before any subtraction board is trained.

1. **The repair works on fresh failures.** In the paper, changing the relative phase between the two tables made subtraction learnable in all 13 failing networks, but those networks were picked after their results were known (Section 7). Here the patients are chosen by a rule fixed now, on fresh networks.
2. **The readability measure still ranks, and we learn whether it beats stronger baselines.** In the paper it ranked at Spearman 0.63, but a measure found afterwards (how alike each neuron's two tables are) ranked at 0.52, and 46 networks could not separate them. Here both, plus the inside gap from Section 6, are sealed as prospective competitors.

Nothing else changes: same architecture, same training recipe, same scripts wherever possible. A failed mark stays failed.

**Reporting commitment.** Whatever the outcome, it is preserved and reported in full. Submitting the paper does not depend on getting the result we want.

## Networks and recipe

Train 96 fresh adders (seeds 2001–2096) with the exact paper recipe, run by `run_test16b`\_rep.py, a copy of run\_test16b.py v3 whose only change is the seed list (see Scripts).

- **Why 96.** In the paper 46 of 48 adders were included and 13 of 46 failed (28%). With about 92 included, we expect about 26 failures, and the chance of getting at least 20 is about 0.95. Twenty fresh failures is enough for the repair marks below.
- **Recipe.** Numbers 0–27; two tables 28 × 128; squared hidden layer; 55-way board; seeded 75/25 split of the 406 pairs, accepted only if shown pairs cover all 55 sums and all 28 distances; AdamW, learning rate 0.005, weight decay 0.1, 20,000 full-batch steps, float64.
- **Inclusion.** An adder is included only if it gets at least 95% of held addition cards right. Excluded seeds are listed, not replaced.
- **Subtraction board.** Tables and bias frozen; new board trained 3,000 full-batch steps with the paper's Adam-plus-decoupled-shrinkage recipe; scored once on held subtraction cards. Pass = at least 90%.
- **Seeds never used before.** Confirmed 2026-12-02 by Grok: no results or weight file on its machine uses seeds 2001–2096.

## Sealed before any subtraction

For every adder, the run computes the four measures from the frozen weights and seals them in two files before any subtraction board is trained: the readability score and count in `predictions.json` (written by the training script), and tables-alike, inside gap and strong-neuron count in `measures.json` (written by run\_sealed\_16b.py, which seals first). Both SHA-256 hashes go into the run's log.txt at the moment they are written.

| Measure | Source | Direction that predicts success |
| --- | --- | --- |
| Readability score and readable count | Paper Section 3, unchanged (thresholds 0.5 and 50%) | Higher score; count 1+ = PASS call |
| Tables-alike | `measures_v2.py, the original tables_match.py formula (see below)` | Less alike |
| Inside gap | measures\_v2.py, the original where\_lost.py formula (held pairs) | Larger gap |
| Strong-neuron count (old baseline B2) | Paper Section 5 | Higher |

The inside gap uses the tables and the bias, and the network's own held-pair list, but no subtraction labels and no board. The direction for each measure is fixed here so nobody can flip it after seeing results.

Superseded the same evening: the original scripts were found (next paragraph). Earlier note, kept for the record: The original where\_lost.py and tables\_match.py could not be found on any machine, so both measures are computed by measures\_v1.py (SHA-256 5bcf92a2a386d5d8dba6447e06b7f6ea9ec4259a16c23e07b8b3148bb61e7041; Python 3 and NumPy only). Tables-alike = mean over the 128 neurons of |cosine| between the centred E1 and E2 columns. It is a reconstruction, not the original script: on the 46 paper networks it gives Spearman 0.518 (paper 0.52) and a paired bootstrap difference from readability of −0.030 to +0.265 (paper −0.03 to +0.27). Inside gap = the hashed all-pairs version from run\_test16d.py v2.1, copied verbatim; it gives 0.6525 on the 46 networks. The paper's held-pairs version could not be authenticated; GPT-6 found the two versions rank the 46 networks at 0.994 agreement, so the sealed P3 calls apply to either. Both measures are computed from the saved adders before any result is opened; neither has anything fitted.

**Measure definitions, final (2026-12-02, 19:50).** the author found the original handoff bundle. Its tables\_match.py and where\_lost.py match the hash prefixes recorded in the paper (ab0a22e2 and f57804f1), as do all nine other scripts in it. measures\_v2.py copies their two formulas line for line: tables-alike = mean |correlation| of each neuron's centred E1 and E2 columns, and inside gap = the held-pairs mirror-gap ratio, exactly as originally planned. Run on the 46 paper networks, it gives the original scripts' per-network values with a difference of 0.0. The reconstruction and the all-pairs substitute are no longer used, so the measures amendment that needed the author's approval is withdrawn.

## Repair arms

Every included adder that fails subtraction (below 90% on held cards) becomes a patient. No hand-picking, no lower cut-off: this removes the paper's main weakness, where patients were chosen after their results were known.

**Screening board versus test boards (guards against regression to the mean, raised by GPT-6).** Patients are picked by the one screening board from the scoring step. That board is never reused. Every arm, including no edit, gets its own new boards from the fixed board seeds, so a patient picked because its screening board was unlucky gets the same fresh chance in the no-edit arm as in the fix arm. The repair effect for each patient is the average, over matched board seeds, of fix score minus no-edit score; each patient contributes one number. We also report how many patients pass in the no-edit arm alone, which shows how much of the original failure was board luck.

Each patient gets every arm below, each followed by fresh subtraction boards from five board seeds, 3001–3005 (the same five for every arm within a patient; confirmed unused by Grok), with the same recipe, using `run_test16d.py` v2.1's edit code, copied verbatim into run\_test16d\_v23.py (see Scripts).

| Arm | What changes in the tables | Paper result (5 patients) |
| --- | --- | --- |
| No edit | Nothing | 53.1% |
| Fix | Every other neuron in each frequency group: E1 main frequency +45°, E2 −45° (gap moves 90°, sum phase kept) | 98.5% |
| Uniform | Every neuron, gap moves 90° | 94.5% |
| Random signs | Same neurons and size as the fix, seeded random signs | 98.3% |
| Same direction | Both tables rotated the same way: sum moves, gap stays | 56.9% |
| Noise | Random noise of the same total size | 44.8% |

The 45°, 135° and 180° doses are dropped to keep the test small; they are not needed for either claim.

**Board seeds.** The paper trained one board per network, so part of any single score is luck of the board's starting weights. Five board seeds per patient and arm average that luck down. They do not average out differences between networks or splits: each network still has one split, and networks remain the unit of the test. Cost is small: about 26 patients × 6 arms × 5 seeds ≈ 780 boards of 3,000 steps.

**Harm check on good networks.** Ten passing networks, drawn with a seeded random draw (draw seed written here before the run: 20261201), get the no-edit and fix arms, each with the five board seeds. For each, record held addition with the original board and held subtraction with a fresh board, before and after.

**Recorded for every run:** held subtraction, held addition with the original board, all 784 addition answers (to count changed answers), same-answer mirror pairs, and readable count after the edit.

## Marks

The repair claim counts as confirmed only if R1, R2 and R3 all pass. Each mark is judged once, on the first run, and a failed mark stays failed.

**Scoring with board seeds.** Each repair score is the mean over the five board seeds for that patient and arm, and R1–R5 are judged on these means. The first seed alone is also reported, to compare with the paper, and the spread across seeds is reported for every patient.

| Mark | Claim | Pass bar |
| --- | --- | --- |
| R1 | Fix repairs fresh failures | At least 80% of patients reach subtraction ≥ 90% and addition ≥ 95% together |
| R2 | Fix beats doing nothing | Mean per-patient gain over no edit (matched board seeds, averaged) at least 20 points, and a paired signed-rank test over patients p < 0.01 |
| R3 | It is the gap, not any change | Fix beats same direction and noise by at least 20 points each |
| R4 | Addition is kept | No patient loses more than 5 points of held addition (original board) under the fix |
| R5 | Mirror errors go | Same-answer mirror pairs drop at least 75% under the fix |
| P1 | Readability still ranks | Spearman with subtraction accuracy ≥ 0.50 |
| P2 | Readability beats tables-alike | Paired bootstrap 95% interval of the Spearman difference lies above 0 |
| P3 | Readability beats the inside gap | Same rule as P2 |
| P4 | Pass/fail rule works | Balanced accuracy ≥ 0.75 |

**Expectations, not marks.** The paper suggests uniform and random signs will also work (mean subtraction above 90%), so the fix is not expected to beat them. The harm check is report-only: we expect 0–2 of the 10 good networks to fall below the 95% addition bar.

**the author's stated expectation on board seeds:** individual seeds will vary, but the repair's average improvement will hold after averaging. A systematic weakness, if there is one, will not average away.

**Honest odds.** P2 and P3 may well fail: in the paper the difference from tables-alike spanned −0.03 to +0.27 on 46 networks. Doubling the sample narrows that interval, but a fail here is a real result, not a reason to change the rule.

## Scripts

Five scripts carry out this protocol, written 2026-12-02 and frozen with these hashes (package v4.1). Grok runs them unchanged, in the order in RUN\_ORDER.txt.

| Script | What it does | SHA-256 |
| --- | --- | --- |
| run\_test16b\_rep.py | Trains the 96 adders, writes and hashes `predictions.json` before any board, trains the screening boards. One-line diff from run\_test16b.py v3: `ADDER_SEEDS = range(2001, 2097)` | `d1ccad9b585295f0458915949520208110e966ce1bb28b7336e32c26ef3134a4` |
| measures\_v2.py | The paper's original tables-alike and held-pairs inside-gap formulas, copied from the recovered scripts; matches them to 0.0 on the 46 paper networks | `68875aeadc269a4e8f47916700d4e7900f13242f7808461af5feec60a677e472` |
| run\_sealed\_16b.py | Runs run\_test16b\_rep.py unchanged and, at the moment the last adder is saved, computes and hashes measures.json and writes the seal into the run's own log.txt, before predictions.json and before any board (GPT-6 v3 review, B1) | `03e3d7027d9f1553a00f1d48f379a2cbced429bf385516bcd91e0b01d9207b5d` |
| run\_test16d\_v23.py | Patients by rule, six arms × board seeds 3001–3005, harm check (draw seed 20261201), addition answers changed out of 784; edit code copied verbatim from v2.1 (checked function by function by Claude, and by AST comparison by GPT-6); no edit = literal copy; saves every edited body and board with held predictions, written atomically and logged in journal.jsonl | `9ee8fbabc3e79b9b70c321a6248c635baa35b950520db421e30c4e4a1d433638` |
| score\_replication.py | v3: also re-derives the whole screening run (all 96 adders, inclusion, readability, every screening score from its saved board) and checks the seal order in log.txt; NumPy only (exact signed-rank written in, checked against SciPy and brute force); authenticates every input and recomputes every score from raw arrays before scoring; NOT EVALUABLE for undefined cases | `50470d69a9d83b7c9a384f48d3f8bf69d6f6e96c475cc81c5acca98bcdcda868` |

**Checks done before freezing (old data only, no fresh network touched).** On the 46 paper networks the scorer reproduces readability 0.633, balanced accuracy 0.709, 36 of 46 calls right, tables-alike 0.518, inside gap 0.652 and the P2 interval (−0.03 to +0.27). The repair script's preflight passed on the paper's saved adders, and its screening board for seed 1607 reproduced the paper's 101 held cards. While testing, the combined rank on those 46 old networks came out at 0.656; this is retrospective and not part of the test.

**Red-team amendments (GPT-6 and Grok, 2 Dec 2026), made before any fresh network was trained.**

- **Scorer hardened (GPT-6 B2).** It stops, scoring nothing, if any input is wrong: script hashes, the screening results file, the patient list (recomputed from the rule), the harm draw (recomputed), board seeds, missing or extra arms, any saved file's hash, any edited body that differs from a fresh recomputation, or any summary that differs from the raw arrays. Eight tampering tests (a repeated patient, wrong seeds, a wrong source hash, an empty harm list, an edited score, a removed arm, a swapped board file, an altered measure) all stopped it.
- **Raw evidence saved (GPT-6 B3).** Every edited body and every board is saved with its held predictions and labels, written atomically, and logged with its SHA-256 the moment it finishes. There is no resume: a crash keeps what was finished, is logged as a deviation, and the step restarts in a fresh folder.
- **Undefined cases (GPT-6 B4).** R5 is NOT EVALUABLE if the pooled no-edit mirror count is 0; P4 if every network passes or every network fails; R1–R5 if there are no patients. Non-finite values stop the scorer. Bootstrap resamples where a Spearman is undefined are dropped and counted.
- **SciPy removed (Grok 1).** The signed-rank test is exact, written in NumPy, and matches SciPy's exact test to 0 difference on 80 random cases.
- **No edit is a literal copy.** v2.2 used a zero-angle round trip that moves weights by up to 4.4e-16. This matters: on old seed 1638 that tiny difference moved the board by 4 held cards (101 against 105 of 196).
- **Screening reproduction is flagged, not a stop.** Because of that sensitivity, and because a different machine gave 1638 a board 6 cards away from Grok's, differences over 3 cards are logged and reported rather than aborting the run. The same applies to the second-machine retrain in step 7: differences are reported, and any over 3 held cards are flagged.
- **Board RNG.** Board seeds 3001–3005 are numpy RNG seeds 53022–53026 (seed + 50021, as in the original recipe).
- **Measures amendment needs the author's approval (GPT-6 B1).** The tables-alike measure is reconstructed and the inside gap is the all-pairs version (see the Sealed section). Resolved the same evening: the original scripts were found and are used instead, so no approval is needed.

**Second GPT-6 review (v3), same evening.** Two blockers, both fixed in package v4. B1: the competitor measures were computed after the boards; now run\_sealed\_16b.py seals them first, and the scorer refuses a run whose log.txt does not show the seal above "predictions written". B2: the scorer trusted the screening results; GPT-6 built a fake one-network package (old seed 1607, readability 999, invented screening score, no screening board) and the v3 scorer accepted it. Now the scorer recomputes the population, inclusion, readability and every screening score from the saved arrays. Seven tampering tests on the screening stage (a missing adder, readability 999, a missing screening board, an invented screening score, the included list shrunk to one, the seal line removed, the seal moved after the boards) all stopped it. Also: P1 is NOT EVALUABLE if its Spearman is undefined, and the falsification table's R3 and P2 rows were reworded so a failed superiority mark is not read as proof of no effect or of equality. Readability is compared to 1e-12, because SVD rounding differed across machines by 8.9e-16.

**Third GPT-6 review (v4), same evening.** Seal timing and the 96-adder check passed. Remaining gaps, fixed in package v4.1: the scorer now also checks `predictions.json` against its hash in log.txt, the order measures sealed → predictions written → boards finished, at least 24 included adders (the runner's own minimum), finite adder and screening-board weights, and the adder hashes and strong-neuron counts sealed in `measures.json`; the strong-neuron count (the fourth measure) is now sealed by the wrapper. Run against GPT-6's own attack script, each of its five synthetic attacks now stops the scorer at the intended check; a genuine old-data run still authenticates. GPT-6 noted that hash checks cannot prove training took place; the remedy is to post both seal hashes as they are written and keep every raw file.

## Pre-specified extra analysis: combined rank

Added 2026-12-02, after the sealed calls and before any run. It is not a mark, and it changes none of R1–R5, P1–P4 or anyone's calls. It is reported whether it does better or worse.

**Formula, locked now.** For every included network, rank it on readability score and on inside gap, with rank 1 = strongest predicted subtraction (higher readability and larger gap both rank higher). Ties get average ranks. The combined score is the plain average of the two ranks, with no weights and nothing fitted:

```latex
C = \frac{R_{\text{readability}} + R_{\text{gap}}}{2}
```

**What is reported.**

- Spearman of the combined score with subtraction accuracy, over all included networks (not just the failures).
- Paired bootstrap 95% intervals (20,000 resamples over whole networks, seed 20261203) for the difference between the combined score and each single measure: readability, inside gap and tables-alike.
- No seeds excluded and no weights adjusted after results are seen.

**Stated expectation (GPT-6).** The combined score will beat readability alone. Whether it also beats the inside gap alone is the less certain question.

Fancier combinations (fitted weights, more measures) stay in the Future Experiments document: fitted on one batch, tested on another fresh one.

## Sealing order and roles

Same roles as the paper, plus one new step that closes its "checking, not replication" gap.

1. **Lock the protocol.** Export this doc, record its SHA-256, and change nothing after that. Any later change is an amendment with a date and a reason.
2. **Calls on the marks, before any run.** Each caller writes yes or no for R1–R5 and P1–P4: the author first, then GPT-6, then Grok. Claude's calls are sealed with a SHA-256 hash and kept from Grok until his are written.
3. **Training and sealing.** Grok runs run\_sealed\_16b.py, which runs the training script unchanged except for the seed list and seals measures.json first. The script writes `predictions.json` and prints its hash before it trains any subtraction board.
4. **Scoring.** The same run trains and scores the boards and writes `results.json` with its hash.
5. **Repair.** Grok runs the repair script on the patients and the harm-check networks; results are hashed.
6. **Audit.** GPT-6 rescores every network and run from the saved files; Claude re-checks every figure against them.
7. **Second-machine retrain (new).** Ten networks picked by a seeded draw (seed 20261202) are retrained from scratch on a second machine. Differences are reported, and any over 3 held cards are flagged (see the red-team amendments).

## Rules and what would prove us wrong

- **Deviations.** If a script must change mid-run (a crash, a path), log the change, its reason and the new hash. Any change to the measures, thresholds, marks or patient rule voids that mark.
- **Too few patients.** If fewer than 15 networks fail, R1–R5 are still scored but reported as underpowered; no extra seeds are added after seeing results.
- **Machine differences.** Up to 3 held cards between machines is noise, as in the paper. Marks are judged on Grok's run.
- **Statistics.** Bootstrap intervals use 20,000 resamples over whole networks (seed 20261203). Patients and harm-check networks are counted as separate networks; repair arms within a patient are not independent.
- **Scripts first.** Every figure in the write-up traces to a saved script and file with a recorded hash, including the bootstrap and signed-rank tests.

**What would prove us wrong.**

| If this happens | It means |
| --- | --- |
| R1 or R2 fails | The repair worked on the paper's five patients but does not hold up on fresh failures |
| R3 fails | The fix did not beat both controls by the preset 20-point margin; this alone does not show that any disturbance helps |
| R4 fails | The repair costs the old skill on fresh networks |
| P1 fails | The paper's ranking result was luck or specific to those 46 networks |
| P2 fails | Readability was not shown to beat tables-alike; failing to show it is better is not proof that the two are equal |

## Sealed calls

Calls are recorded in the order written. Each file's SHA-256 was taken at 2026-12-02 22:38 UTC, before any run.

| Caller | R1 | R2 | R3 | R4 | R5 | P1 | P2 | P3 | P4 | Failures guessed | File SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| the author | yes | yes | no | yes | yes | yes | yes | no | yes | 26 of \~92 | `f70c3f6189d23ac929031f598e34576c829a7fff284eff9360c12c75c03e6269` |
| Claude Opus 5.5 | yes | yes | yes | yes | yes | yes | no | no | no | 25 | `dd8a72b01650df1684afee96505827909449e4689f9a33723e3e9aaa383724bc` |
| GPT-6 | yes | yes | no | no | yes | yes | no | no | no | 27 (saw the author's calls first) | `ba513ba587756c4450adceec8c2936ff28afc7886ddd0c80593bd3bbbf4dce09` |
| Grok 4.7 | yes | yes | yes | yes | yes | yes | yes | no | no | 26 | `d8e588ccb47e7b8c3bf67159eaa25c142d388699269d958f06ef3eab0172687e` |

Claude's file was opened at 22:47 UTC, after Grok's calls were written, and its SHA-256 matches the value recorded at 22:38. The open questions noted at the time (seed range, measure scripts, board-seed count) were all settled without changing any mark, so these calls stand.
