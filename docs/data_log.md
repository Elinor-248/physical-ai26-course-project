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
