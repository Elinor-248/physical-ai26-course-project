# Data Collection Log

## toyblocks_sm_v1 (baseline)

- Dataset: PhysicalTIIPM/toyblocks_sm_v1
- Revision: 336d34d5736ba0957a2ae7a99e8e23a12f9c65d4
- URL: https://huggingface.co/datasets/PhysicalTIIPM/toyblocks_sm_v1
- Task: HCIS-ToyBlocksCollection-SingleArm-v0
- Method: state machine (scripts/datagen/generate.py), 100% of episodes
- Task config: unchanged (default randomization, lighting, and task text)
- Collected on: 2026-12-03, GlowsAI, NVIDIA GeForce RTX 4090

Command:

    python scripts/datagen/generate.py \
      --task HCIS-ToyBlocksCollection-SingleArm-v0 \
      --num_envs 4 --num_demos 40 --seed 1000 \
      --device cuda --enable_cameras --headless \
      --record --use_lerobot_recorder \
      --lerobot_dataset_repo_id PhysicalTIIPM/toyblocks_sm_v1

Results:

| Item | Value |
|---|---|
| Attempts | 40 |
| Saved episodes | 25 |
| Success rate | 62.5% |
| Total frames | 60,625 |
| FPS | 60 |
| Frames per episode | 2,425 (about 40.4 s) |
| Wall-clock time | 116 min |

Initial object positions (x, y in meters, relative to the env origin; z = 0.393 for all):

| Object (column order) | x range | y range |
|---|---|---|
| object 1 | 3.202 - 3.300 | 0.901 - 1.000 |
| object 2 | 3.353 - 3.449 | 0.756 - 0.849 |
| object 3 | 3.454 - 3.548 | 0.865 - 0.946 |

Notes:

- Every saved episode has exactly 2,425 frames. The state machine follows the
  same timing in each run, so the trajectories have little behavioral diversity.
- Each block starts inside its own region of about 10 x 10 cm, and the regions
  do not overlap. All 25 episodes have distinct initial positions, so parallel
  recording with num_envs=4 did not duplicate episodes.
- Two earlier test runs (toyblocks_test: 2/5 successful, num_envs=1;
  toyblocks_test_parallel: 5/8 successful, num_envs=4) were used only to check
  the pipeline and were not uploaded.
- Running 4 environments in parallel cut the time per attempt from roughly
  8-10 min to about 3 min.
- Any later batch appended with --resume must use a different --seed to avoid
  repeating the same initial object positions.
