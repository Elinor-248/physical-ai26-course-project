# E3: V2 training and evaluation (2026-12-10)

Model: ACT trained on `PhysicalTIIPM/toyblocks_sm_v2_combined` @2b53558fc8e6cc0a492c9137d6a438c488f6081d
(V1 @336d34d + V2 @1ff873f, 83 episodes, 204,021 frames). Same settings as the V1 model except
68,000 steps and save_freq 20,000 (`C_analysis/run_train.sh`).

| Checkpoint | HF model repo | revision |
|---|---|---|
| 20K | PhysicalTIIPM/toyblocks_act_v2_20k | fb147533c92ec3b5f4e406696f69ac09e039c32a |
| 68K | PhysicalTIIPM/toyblocks_act_v2_68k | 0772f06740997da05cc5343df6ffe8929f2638b1 |

Evaluation: 20 episodes, 4 envs, seed 42 (`C_analysis/run_e1.sh`, GlowsAI RTX 4090).

| Rollout log | Eval file | Checkpoint | Success |
|---|---|---|---|
| 20261210-064033.jsonl | eval/toy_blocks_collection_eval.py (official) | 68K | 9/20 (45%) |
| 20261210-065916.jsonl | eval/toy_blocks_collection_eval.py (official) | 20K | 7/20 (35%) |
| 20261210-071555.jsonl | C_analysis/eval/toy_blocks_collection_eval_indist.py | 68K | 11/20 (55%) |

Files
- `*.jsonl`: rollout logs (per-episode status, start positions, lighting)
- `logs/`: rollout console logs (E3_*) and the training log (train_*)
- `compare_E3.txt`, `compare_E1.txt`: `scripts/store.py compare` reports (E1 = V1 model on the V1 store)
- `verify_combined.txt`: Gate 2 on the merged dataset (positions 12/12, lighting 9/9)
- `figures_compare/`: compare heatmaps with succeeded/failed runs per cell
- Per-step trajectory CSVs (about 37 MB each) are not in git; ask C.
