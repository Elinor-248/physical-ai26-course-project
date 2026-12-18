# ADV1: Advanced Level (color sorting) training and evaluation (2026-12-18)

Model: ACT trained on `PhysicalTIIPM/colorsort_sm_v1` @5dc029d3351dfca9176180b59bcfe3d5ad306d52
(89 episodes, 216,831 frames, bin orders 0-4; order 5 held out). Same settings as the Entry Level
models (ACT defaults: chunk 100, ResNet-18, lr 1e-5; batch 8, seed 1000, no image augmentation)
except 102,000 steps and save_freq 34,000 (`C_analysis/run_train.sh` with
`DATA=colorsort_sm_v1 JOB=colorsort_act_v1 STEPS=102000 SAVE_FREQ=34000`).
GlowsAI RTX 4090, about 2 h 20 min; loss 1.97 -> about 0.04.
Policy inputs (checked in the 34K config.json): observation.state, observation.images.front,
observation.images.wrist. Object and bin positions are recorded but are not policy inputs.

| Checkpoint | HF model repo | revision |
|---|---|---|
| 68K | PhysicalTIIPM/colorsort_act_v1_68k | d15c9ae12ff6eb4e0ebe9f8575659ce6b4f150e9 |
| 102K | PhysicalTIIPM/colorsort_act_v1_102k | c88f2b0d45f1604edf5ae75e1af620a8b306060e |

Evaluation: 20 episodes, 4 envs, seed 42, block jitter +/-3 cm (`C_analysis/run_adv.sh`).
seen = `eval_advanced/color_sorting_eval.py` (orders 0-4); heldout = `eval_advanced/color_sorting_heldout_eval.py` (order 5).

| Rollout log | Eval | Checkpoint | Success | Mean blocks correct (of 3) |
|---|---|---|---|---|
| 20261218-062735.jsonl | seen | 68K | 19/20 (95%) | 2.90 |
| 20261218-064613.jsonl | heldout | 68K | 0/20 (0%) | 1.00 |
| 20261218-070825.jsonl | seen | 102K | 18/20 (90%) | 2.70 |
| 20261218-072740.jsonl | heldout | 102K | 0/20 (0%) | 0.95 |

Finding: seen runs have no wrong-bin placements (failures are drops). In heldout runs the blue and
red blocks go to each other's bins (68K: blue -> red bin 19/20, red -> blue bin 14/20; 102K: 16/20
and 19/20), while green is correct 19/20. The placements match training order 4 (blue, red, green
from y = 0.60 to 1.00), which differs from the held-out order 5 (red, blue, green) only by the
red/blue swap. This is consistent with the policy recalling a memorized layout rather than
matching bins by color.

Placement match (`C_analysis/adv_placement_match.py`): the point where each block is released was
compared with the mean release points of the training demos of each order. 19/20 held-out episodes
(68K and 102K alike) are nearest to order 4; the mean distance is 5.2 cm (68K) and 3.1 cm (102K) to
order 4 against 13.8 and 14.3 cm to the correct order 5. Check: every demo is nearest to its own order
(89/89) and 19/20 seen episodes are nearest to their real order. Pick order is green > blue > red in
every demo and every rollout, so it does not tell the orders apart.

Files
- `*.jsonl`: rollout logs (per-episode status, start positions incl. bins, lighting)
- `logs/`: rollout console logs (adv_*). The training log was on a GlowsAI instance that became
  unreachable and was released, so it is not here.
- `summary.txt`: `C_analysis/adv_summary.py` output for the four runs
- `per_episode.csv`: one row per episode (bin order, status, outcome of each block, wrong-bin target)
- `placement_match.txt`, `placement_match_per_episode.csv`, `placement_match.png`: release points of
  the held-out episodes against the training demos (top view)
- Per-step trajectory CSVs (17-44 MB each) are not in git; ask Elinor (~/physicalai26-hw/ADV_results).
