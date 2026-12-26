# ADV2: color sorting, layout v2 (2026-12-22 to 12-25)

Model: ACT trained from scratch on `PhysicalTIIPM/colorsort_sm_v2` @4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2
(107 episodes, 262,114 frames, 20 training bin orders; orders 2, 10, 13, 23 held out). Same settings as ADV1:
ACT defaults (chunk 100, ResNet-18, lr 1e-5), batch 8, seed 1000, 102,000 steps, save_freq 34,000.

| Checkpoint | sha256 of model.safetensors | HF revision |
|---|---|---|
| 68K | 547fa7dfd9c5c6987ee98c8aecbf23478655240635d6deb4e353d67dbc48871c | not uploaded |
| 102K | 82be62df3f40efacd56a0e44db46b0f26e5f3d91ba64f53f346294469ae48881 | `PhysicalTIIPM/colorsort_act_v2_102k` @9c283fdd387bf16d4995a56972237f1bc4405bbc |

Evaluation: `C_analysis/run_adv.sh`, 20 episodes per test, 4 envs, seed 42. Success = all three blocks in the
bin of their own color. `horizon` = actions executed per policy inference.

| Checkpoint | Horizon | Initial states | seen (20 orders) | held-out id 23 | held-out, 4 orders |
|---|---|---|---|---|---|
| 68K | 100 | A | 9/20 | 0/20 | 2/20 |
| 102K | 100 | A | 11/20 | 1/20 | 5/20 |
| 102K | 50 | B | 6/20 | 0/20 | 1/20 |
| 102K | 100 | B | 10/20 | 1/20 | 4/20 |

Initial states A = code at 5303272. B = code at 55231ac, after the course seed fix was added to
`rollout_trace.py` and to the bin shuffle. B is identical across runs, so B runs can be compared episode by
episode. A and B are different draws, so they cannot.

Findings
- Horizon 50 vs 100 (B, 60 paired episodes): only-50 successes 3, only-100 successes 11, McNemar p = 0.057.
  Most of the gap is missed grasps (38 vs 9 blocks not lifted).
- 102K, horizon 100, B, id 23 over both held-out tests (25 episodes): blue went into the red bin 17 times and
  into its own bin 2 times. Blue never went into the red bin on the other orders (35 episodes).
- Compared with v1 (seen 19/20 and 18/20), success on seen orders is lower. v2 has more bin orders and bin
  position jitter, so the tasks are not the same difficulty.

Limits: one training seed, 20 episodes per test.

Files
- `*.jsonl`: rollout logs; `logs/`: console logs and the training log
- `summary.txt`, `per_episode.csv`: output of `C_analysis/adv_summary.py`
- Per-step trajectory CSVs (about 40 MB each) are not in git; ask 誌鈞 (role C).
