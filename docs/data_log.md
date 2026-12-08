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


## toyblocks_sm_v2

- Dataset: PhysicalTIIPM/toyblocks_sm_v2
- Revision: 1ff873f42520f44abb0a893fa2b265db745a5dfd
- URL: https://huggingface.co/datasets/PhysicalTIIPM/toyblocks_sm_v2
- Episodes: 58 (143,396 frames, 60 fps)
- Trial dataset: PhysicalTIIPM/toyblocks_sm_v2_trial @ 3418c6bb42d8da8fefd815c09d07745589e7bece (5 of 8 saved; used only for Gate 1)
- Method: state machine, 100% of episodes
- Collected on: Dec 7-8, 2026, GlowsAI, NVIDIA GeForce RTX 4090

### Code changes (main branch)

- env_cfg (`toy_blocks_collection_env_cfg.py`): batch selected with the environment variable `V2_BATCH=a|b|c`. Any batch sets lighting to intensity 2500-8000 and 3000-6500 K, and `reference_weights` to name 0.5 / color 0.5 (same as `eval/`). With `V2_BATCH` unset, every value matches V1.
- State machine (`toy_blocks_collection.py`):
  - Per-object xy offset U(-2, 2) cm added to the hover target and faded out over the first 60% of approach; no offset during grasp.
  - Hover U(200, 300) and approach U(80, 130) steps redrawn at each reset; the drawn durations are printed once per round.
  - `MAX_STEPS` raised to 2,770 to cover the longest timeline.
  - Early stop: a round now stops early only when every env has failed. Before this fix, one env dropping a block outside the box stopped the whole round, so all other envs in that round were lost. This changes collection efficiency only, not the saved trajectories.
  - Switches: `_APPROACH_XY_JITTER = 0.0`, `_RANDOMIZE_PHASE_DURATIONS = False`, and `_EARLY_FAILURE_REQUIRES_ALL_ENVS = False` restore V1 behavior.
- V1 was collected with the unchanged state machine at commit 8488e93.

### Batches

| Batch | green | blue | red | Jitter |
|---|---|---|---|---|
| a (eval layout) | (3.45, 0.82) | (3.33, 0.82) | (3.39, 0.72) | +/-3 cm |
| b (rotation 1) | (3.33, 0.82) | (3.39, 0.72) | (3.45, 0.82) | +/-4 cm |
| c (rotation 2) | (3.39, 0.72) | (3.45, 0.82) | (3.33, 0.82) | +/-4 cm |

| Run | Batch | Seed | num_envs | Attempts | Saved | Rate | Early-stop fix |
|---|---|---|---|---|---|---|---|
| Dec 7 | a | 2001 | 4 | 36 | 15 | 42% | no |
| Dec 8 | b | 2002 | 8 | 16 | 10 | 63% | yes |
| Dec 8 | c | 2003 | 8 | 16 | 4 | 25% | yes |
| Dec 8 | a | 2004 | 8 | 8 | 8 | 100% | yes |
| Dec 8 | c | 2005 | 8 | 24 | 21 | 88% | yes |
| Total | | | | 100 | 58 | 58% | |

Per batch: a 23, b 10, c 25.

The first batch c run reached only 25%, and the second reached 88% with the same settings and a different seed. The cause is not known yet.

### Gate 1 (trial run)

5 of 6 automatic checks passed (`C_analysis/e0d_grasp_analysis.py --gate1`, baseline V1). The failed check was the median horizontal distance at gripper close, 1.59 cm against a 1.5 cm limit. All 15 grasps held the block (width at least 29.1 mm, 0% empty closes) and lifted it at least 21.5 cm. The first grasp of each episode (green block) closed at a median of 0.8 cm, compared with 0.9 cm in V1. Collection continued with the +/-2 cm offset so that one dataset does not mix two settings. A visual check of 3 episodes confirmed the arm hovers off-center and then aligns before the grasp.

### Coverage of V1 + V2 (`A_tools/scan_diversity.py`, a first check; formal Gate 2 is C's `scripts/store.py verify`)

- Eval-region positions (each color's eval center +/-3 cm, 2x2 grid, at least 2 per cell): 12/12 cells met (V1 alone: 0/12).
- Lighting (2500-8000, 3000-6500 K, 3x3 grid, at least 2 per cell): 9/9 cells met (V1 alone: 1/9).
- Color x eval position (episodes within 6 cm of each position):

| Block | P_green (3.45, 0.82) | P_blue (3.33, 0.82) | P_red (3.39, 0.72) | elsewhere |
|---|---|---|---|---|
| green | 23 | 10 | 25 | 25 |
| blue | 37 | 32 | 14 | 0 |
| red | 12 | 25 | 23 | 23 |

The blue count at P_green includes V1 episodes, because V1's blue start region lies within 6 cm of that position.

- Timing: 83 episodes have 13 distinct lengths, from 39.6 to 42.9 s. All envs in a round share one timeline, and only hover and approach vary.
- Task text: V2 has 36 name-form and 22 color-form episodes (ACT ignores task text).

### Notes

- With `--resume`, `--num_demos` is the target total number of episodes in the dataset, not the number of new attempts. Set it to (current count + attempts); otherwise the run is skipped with "nothing to do".
- `hf download` with two `--include` flags keeps only the last one; download `data/` and `meta/` in separate commands.
- While collection is running, the dataset cannot be read (`Parquet magic bytes not found`); stop with Ctrl+C and wait for the prompt before reading or uploading.
- On these hosts each round took about 36 min with 4 envs and about 55-60 min with 8 envs (V1 host: about 12 min with 4 envs). GPU use stayed near 12% with no CPU steal, so the simulation was CPU-bound.

## Handoff to B (training on V1 + V2)

1. Merge (Stage 0 has not been tested yet). LeRobot 0.4.4 cannot train on several datasets at once, so merge first:

       lerobot-edit-dataset \
         --repo_id PhysicalTIIPM/toyblocks_sm_v2_combined \
         --operation.type merge \
         --operation.repo_ids "['PhysicalTIIPM/toyblocks_sm_v1', 'PhysicalTIIPM/toyblocks_sm_v2']"

   Do not pass `--root`. Check that the merged dataset has 83 episodes before training, and record its revision.

2. Training steps: V1 + V2 is about 204,000 frames, 3.4 times V1. With 20,000 steps at batch 8 (160,000 samples), the model would not see every frame even once, while the V1 model saw each frame about 2.6 times. To compare V1 and V2 fairly, scale the steps to the data size (about 68,000 steps for the same number of passes as V1).

3. Revisions to cite: V1 336d34d5736ba0957a2ae7a99e8e23a12f9c65d4, V2 1ff873f42520f44abb0a893fa2b265db745a5dfd.
