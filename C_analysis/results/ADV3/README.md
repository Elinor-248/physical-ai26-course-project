# ADV3: does adding the missing red/blue slot pair fix order 23? (2026-12-25 to 12-26)

Question: no v2 training order has red at y = 0.76 together with blue at y = 0.89. Only held-out orders 2 and 23
use that pair. If this gap causes the red/blue error on order 23, demos of order 2 should reduce it.
Criterion set before the run: blue correct in at least 8/20 episodes on order 23 (baseline 2/20).

Data: 22 new state-machine episodes of order 2 (53,204 frames, 32 attempts, seed 7002, 8 envs; successes per
round 8, 6, 8, 0), merged with `colorsort_sm_v2` @4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2 by
`C_analysis/merge_v3.py`. Result: 129 episodes, 315,318 frames; orders 10, 13 and 23 have 0 episodes.
Model: ACT from scratch, same settings as ADV2 (102,000 steps, seed 1000).
Checkpoint 102K: sha256 813b585cfd1176c1fe8d9f84591e012c988f2b9cb16e9892e63b87ddc7a924a6.
Hugging Face: dataset `PhysicalTIIPM/colorsort_sm_v3_id2` @e49c26e3fc982a25dcad453d18042bd341179b82,
checkpoint `PhysicalTIIPM/colorsort_act_v3_102k` @04852bd0fc23405cc0f4f84f32bd60fe3769a68c.

Evaluation: horizon 100, 20 episodes per test, 4 envs, seed 42, the same initial states as the ADV2 "B" runs.
Order 2 is now a training order, so only 10, 13 and 23 count as held out for this model.

| Test | Measure | v2 (107 ep.) | v3 (129 ep.) | McNemar p |
|---|---|---|---|---|
| held-out id 23 | success | 1/20 | 0/20 | 1.000 |
| held-out id 23 | blue correct | 2/20 | 2/20 | 1.000 |
| held-out id 23 | red correct | 13/20 | 5/20 | 0.039 |
| seen (20 orders) | success | 10/20 | 10/20 | 1.000 |
| 4 orders (2, 10, 13, 23) | success | 4/20 | 5/20 | 1.000 |
| of which 10 and 13 only | success | 3/10 | 3/10 | |

Conclusion: the criterion was not met. Adding this slot pair alone did not fix order 23, and success on the
held-out orders 10 and 13 did not change.

Open question, not tested: order 23 = (empty, red, blue, green) from near to far differs from training order
21 = (empty, blue, red, green) only by the red/blue swap, and order 21 is the only training order with green in
the far slot and the near slot empty. The policy may treat order 23 as order 21. The same error was not seen
on orders 10 and 13, although they also have a swapped partner in training.

Limits: one training seed per dataset, 20 episodes per test, p-values not corrected for multiple comparisons.
The drop in red was not a planned outcome.

Files
- `*.jsonl`: rollout logs; `logs/`: console, training and recording logs
- `summary.txt`, `per_episode.csv`: output of `C_analysis/adv_summary.py`
- `compare_v2_v3.txt`: output of `C_analysis/adv_compare.py`
- Per-step trajectory CSVs (about 40 MB each) are not in git; ask 誌鈞 (role C).
