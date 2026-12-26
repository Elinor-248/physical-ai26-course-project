## Advanced Level: Color Sorting (Role A: environment and data collection)

### Task

- Gym id: `HCIS-ColorSorting-SingleArm-v0`
- Files:
  - `packages/simulator/src/simulator/tasks/color_sorting/__init__.py`
  - `packages/simulator/src/simulator/tasks/color_sorting/color_sorting_env_cfg.py`
  - `packages/simulator/src/simulator/datagen/state_machine/color_sorting.py`
  - Registration lines in `packages/simulator/src/simulator/tasks/__init__.py` and `scripts/datagen/generate.py`
- Goal: put each block into the bin of the same color. Task text: "put the {green_block}, the {blue_block} and the {red_block} into the bins of the same color."
- Blocks: green Bridge, blue Cylinder, red Triangle at the evaluation positions (3.45, 0.82), (3.33, 0.82), (3.39, 0.72), each with ±4 cm jitter and at least 8 cm apart.
- Bins: the Entry Level storage box at 0.5x size, tinted green, blue and red, kinematic (fixed in place). Bin slots: (3.00, 0.60), (3.00, 0.80), (3.00, 1.00).
- Bin order: 6 permutations (ids 0-5). Id 5 (red, blue, green from y = 0.60 to 1.00) is held out. The training data uses ids 0-4. The environment variables `ADV_PERMS` and `ADV_HOLDOUT` select the permutations.
- Lighting: intensity 2500-8000, color temperature 3000-6500 K (same as `eval/`).
- Success: every block lies inside its own-color bin, measured in the bin frame.
- Bin positions are recorded with the blocks (`tracked_object_names`), so the permutation of each episode can be recovered from the data.

### Problems found and fixed

1. Course update (12/14) merged from upstream with no conflicts. The update moved joint damping into the robot config, so I removed `write_joint_damping_to_sim(damping=10.0)` from the color sorting state machine, as upstream did for toy blocks.
2. Bin scale. The storage box USD already carries scale 0.01. Setting `scale=(0.5, 0.5, 0.5)` replaced that value instead of multiplying it, so each bin was 50 times too large and covered the whole table. This caused bins to be thrown off the table at spawn and blocked every grasp. Fixed with `scale=(0.01 * BIN_SCALE,) * 3`. I found it by saving camera frames during a headless run.
3. Bins set to kinematic so the arm cannot push them.
4. Green grasp. A diagnostic run showed blue and red were placed correctly in 8/8 attempts, while every failure was a missed green grasp at the far position (3.45, 0.82). Moving the green grasp 1.5 cm away from the robot base (`_GRASP_RETREAT_PER_OBJECT["green_block"] = -0.015`) raised the pilot success rate from 2/8 to 10/16. Moving it 1.5 cm toward the base gave 0/16.

### Dataset v1

| Item | Value |
|---|---|
| Dataset | `PhysicalTIIPM/colorsort_sm_v1` |
| Revision | `5dc029d3351dfca9176180b59bcfe3d5ad306d52` |
| Successful episodes | 89 |
| Attempts | 152 (59% success) |
| Frames | 216,831 |
| Seed | 4001 |
| Parallel envs | 8 |
| Permutations | ids 0-4 (id 5 held out) |
| Date and machine | Dec 17, 2026, GlowsAI RTX 4090, about 8 hours |

Command:

```bash
python -u scripts/datagen/generate.py --task HCIS-ColorSorting-SingleArm-v0 \
  --num_envs 8 --num_demos 150 --seed 4001 --headless --enable_cameras \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id PhysicalTIIPM/colorsort_sm_v1
```

Successes per round (8 envs each):

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Success | 5 | 8 | 6 | 2 | 7 | 6 | 8 | 8 | 0 | 6 | 0 | 8 | 0 | 5 | 0 | 0 | 6 | 6 | 8 |

Five rounds ended at 0/8 right after they started. All envs share one timeline, and the round stops early only when every env has failed, so these were rounds where all eight envs missed the first grasp. They saved no frames and do not affect the dataset. One episode was aborted because an object fell off the table.

### Handoff to B

- Train on `PhysicalTIIPM/colorsort_sm_v1` at the revision above.
- In-distribution evaluation: permutations 0-4 (default `ADV_PERMS`).
- Held-out evaluation: set `ADV_PERMS=5` to test the bin order that never appears in training.
- An evaluation file for this task under `eval/` does not exist yet.
- For reference, V2 (58 episodes) reached 9/20 at 68K steps. This dataset has about 50% more episodes, so I suggest checking at least 68K and 100K steps.

### Dataset v2 (layout v2)

#### Why v2

The policy trained on v1 scored 0/20 on the held-out bin order (red, blue, green). In
v1 the green bin sits in the far slot in only one training order (blue, red, green), so
the policy learned "green bin far -> use that order" instead of reading the color of
each bin. It placed green correctly and swapped blue and red every time. With only three
slots, any held-out order shares a cue with exactly one training order, so position
jitter alone cannot remove this shortcut. v2 adds a fourth slot so that the same cue
appears with several different red and blue positions in training.

#### Layout changes (`ADV_LAYOUT=v2`)

| Item | v1 | v2 |
|---|---|---|
| Slots (y, all at x = 3.00) | 0.60, 0.80, 1.00 | 0.63, 0.76, 0.89, 1.02 (3 of 4 used per episode) |
| Bin yaw | long side along y | turned 90 degrees, short side (~10.4 cm) along y |
| Bin orders | 6, id 5 held out | 24, ids 2, 10, 13, 23 held out |
| Bin position jitter (train) | none | x +/-3 cm, y +/-1 cm |
| Bin position jitter (eval) | none | x +/-2 cm, y +/-1 cm |

Held-out id 23 = (3, 2, 1): red, blue, green from near to far, the same color order as
v1 id 5. Its sibling id 21 = (3, 1, 2), with red and blue swapped, is in training.
Every (color, slot) pair appears in at least 4 training orders.

v1 behavior is unchanged when `ADV_LAYOUT` is unset.

#### Pilot runs (4 envs, 16 attempts each)

| Slots (y) | Success | Note |
|---|---|---|
| 0.55, 0.70, 0.85, 1.00 | 6/16 | slot 0.55 placed 5/11 vs 10/13, 9/12, 10/12 for the others; too close to the robot base (y = 0.35) |
| 0.63, 0.76, 0.89, 1.02 | 10/16 | used for collection |

#### Collection

| Item | Value |
|---|---|
| Dataset | `PhysicalTIIPM/colorsort_sm_v2` |
| Revision | `4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2` |
| Successful episodes | 107 |
| Attempts | 200 (54% success) |
| Frames | 262,114 |
| Seed | 6001 |
| Parallel envs | 8 |
| Date and machine | Dec 19-20, 2026, GlowsAI RTX 4090, about 12 hours |

Command:

```bash
ADV_LAYOUT=v2 python -u scripts/datagen/generate.py --task HCIS-ColorSorting-SingleArm-v0 \
  --num_envs 8 --num_demos 200 --seed 6001 --headless --enable_cameras \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id PhysicalTIIPM/colorsort_sm_v2
```

Successes per round (8 envs each):

| Round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Success | 6 | 5 | 7 | 8 | 7 | 6 | 7 | 7 | 6 | 0 | 4 | 6 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 7 | 6 | 4 | 6 |

Eight rounds ended at 0/8 right after they started: all envs share one timeline and the
round stops early only when every env fails, so these were rounds where all eight envs
missed the first grasp. They saved no frames. Three episodes were aborted because an
object fell off the table. Excluding the 0/8 rounds, the success rate was 107/136 (79%).

#### Checks (`A_tools/scan_bin_perms.py --layout v2`, `A_tools/scan_diversity.py`)

- All 20 training orders present (2-10 episodes each); all 4 held-out orders have 0 episodes.
- Sibling of the key held-out order, id 21 (blue, red, green on the far three slots): 7 episodes.
- Bin offsets from slot centers: x -0.030..+0.030 m, y -0.010..+0.010 m.
- Block start positions within +/-4 cm of the eval layout; all 2x2 eval-region cells covered for each block.
- Lighting 2504-7987 intensity, 3028-6499 K; all 9 cells covered.
- Task text: color 59, name 48.
- Episode length 39.1-42.0 s.

#### Handoff to B

- Train on `PhysicalTIIPM/colorsort_sm_v2` at the revision above, with the same settings as v1 (68K and 102K steps), so any change in success comes from the data.
- Prefix every training and evaluation command with `ADV_LAYOUT=v2`.
- Do not set `ADV_HOLDOUT=5` (remove line 31 of `C_analysis/run_adv.sh`). With `ADV_LAYOUT=v2` that value is wrong and the environment prints a warning.
- Evaluation files in `eval_advanced/`:
  - `color_sorting_v2_eval.py`: the 20 training orders.
  - `color_sorting_v2_heldout_eval.py`: id 23 only, compare with v1 (0/20).
  - `color_sorting_v2_heldout_all_eval.py`: all 4 held-out orders.
- `C_analysis/adv_summary.py` and `adv_placement_match.py` hard-code the v1 bin yaw and slots. For v2 use `BIN_ROT = (1, 0, 0, 0)` and slots y = 0.63 / 0.76 / 0.89 / 1.02.
