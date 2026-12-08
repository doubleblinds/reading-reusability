# Prospective replication (paper Section 9)

Everything needed to check the replication, with names removed for double-blind review.

| Item | What |
| --- | --- |
| `scripts_v4.1/` | The five locked scripts, `RUN_ORDER.txt` and `SHA256SUMS.txt`, byte-identical to the locked package |
| `LOCKED_protocol_REDACTED.md` | The locked protocol with the author's name replaced. The locked original's SHA-256 is `529a2088af22b75ae86a53ece18131b14bd7d36ecdb4d909a88f7accb2276ded`; this redacted copy hashes differently because names were removed |
| `sealed_calls_redacted/` | The four callers' sealed calls, names removed. Hashes of the sealed originals are listed below |
| `results_zip_part_aa`, `results_zip_part_ab` | The complete output of the run, split in two for upload limits. Rejoin them, then check the hash (see below) |
| `step7_second_machine/` | The second-machine retrain of 10 seeded-drawn networks: the driver script and one result file per network |
| `RECORD.md` | Everything that happened after the lock: deviations, where the run was done, the seal record, results, both audits, step 7 and the failed attempts |

## Rejoin and check the run's output

```
cat results_zip_part_aa results_zip_part_ab > replication_results_2026-12-06.zip      # Windows: copy /b results_zip_part_aa+results_zip_part_ab replication_results_2026-12-06.zip
sha256sum replication_results_2026-12-06.zip
# must be dd32d4b9dbfa64a3a30b2fb926db6bcd2b9151c00e063ebff5f69d044260820f (the file both auditors checked)
```

It holds `out_test16b_full/` (96 adders, screening boards, `measures.json`, `predictions.json`, `results.json`, `log.txt`),
`out_rep16d_full/` (1,200 saved bodies and boards, `journal.jsonl`, `log.txt`), `scores.json`, `step1.txt`–`step4.txt`,
`env_check.txt`, `status.txt`, `RUN_ALL.bat` and the scripts as run.

## Re-score it

```
python scripts_v4.1/score_replication.py out_test16b_full out_rep16d_full scores_check.json
```

On a different machine the unmodified scorer stops at `body_fix_2004.npz`. One of its checks demands an exact match
between saved and recomputed edited tables, and machines differ by at most 3.3e-16. The other checks are unaffected
(see RECORD.md, Audit 1). Allowing 1e-12 in that one check reproduces every mark and number exactly.

## Sealed-call file hashes (originals, taken before any run)

| Caller | SHA-256 |
| --- | --- |
| the author | f70c3f6189d23ac929031f598e34576c829a7fff284eff9360c12c75c03e6269 |
| Claude Opus 5.5 | dd8a72b01650df1684afee96505827909449e4689f9a33723e3e9aaa383724bc |
| GPT-6 | ba513ba587756c4450adceec8c2936ff28afc7886ddd0c80593bd3bbbf4dce09 |
| Grok 4.7 | d8e588ccb47e7b8c3bf67159eaa25c142d388699269d958f06ef3eab0172687e |

The unredacted originals, which match these hashes, are available to the editors on request.
