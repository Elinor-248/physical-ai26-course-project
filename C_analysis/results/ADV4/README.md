# ADV4: does giving the policy the bin coordinates fix order 23? (CS-v2-BinPos, 2026-12-26)

Question: does the red/blue error on order 23 come from failing to locate the bins in the images?
Criterion set before the run: blue correct in at least 8/20 episodes on order 23 (baseline 2/20).

This is a diagnostic model, not a vision-only policy: the coordinates come from the simulator.

Data: `PhysicalTIIPM/colorsort_sm_v2` @4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2 (107 episodes, 262,114 frames).
No new recording. `C_analysis/make_v2_binpos.py` adds `observation.environment_state`: the x and y of the green,
blue, and red bins, scaled as (x - 3.00) / 0.03 and (y - 0.825) / 0.13.
Model: ACT from scratch, same settings as ADV2 (102,000 steps, seed 1000).
Checkpoint 102K: `PhysicalTIIPM/colorsort_act_v2_binpos_102k` @8c9a4f6a769bd01eca59a989c55c542cc76bb2e0,
sha256 1c58293bbce83226864470f7e5ceaedf6409d34812d55daedbc52a22a87457a3.

Evaluation: horizon 100, 20 episodes per test, 4 envs, seed 42.

| Test | Measure | CS-v2-102K | CS-v2-BinPos | McNemar p |
|---|---|---|---|---|
| held-out id 23 | success | 1/20 | 0/20 | |
| held-out id 23 | blue correct | 2/20 | 0/20 | |
| held-out id 23 | red correct | 13/20 | 4/20 | 0.022 |
| seen (20 orders) | success | 10/20 | 12/20 | |
| 4 held-out orders | success | 4/20 | 5/20 | |

Conclusion: the criterion was not met. Over all 25 episodes with order 23, the blue block went into the red bin
23 times. Because the error remained with exact coordinates, failing to see the bins is unlikely to be the only
cause. How much the model used the coordinates was not tested.

Limits: one training seed, 20 episodes per test, p-values not corrected for multiple comparisons. The change in
red was not a planned outcome.

Reproduce, from the repo root on this branch: `bash C_analysis/run_a.sh check`, then `bash C_analysis/run_a.sh full`.

Files
- `*.jsonl`: rollout logs; `logs/`: console logs and the training log
- `summary.txt`, `per_episode.csv`: output of `C_analysis/adv_summary.py`
- `C_analysis/bin_state.py`, `make_v2_binpos.py`, `run_a.sh`: code for this test
- `C_analysis/rollout_trace.py`: now also passes the bin coordinates when a checkpoint needs them
- Per-step trajectory CSVs (about 35 to 44 MB each) are not in git.
