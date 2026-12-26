# Advanced Level: reproducibility checklist (color sorting)

Hardware used: one RTX 4090 (GlowsAI), Ubuntu 24.04, Isaac Sim 5.1. Run everything from the repository root on
branch `advanced_project`.

## 1. Setup

- [ ] `sudo apt-get install -y ffmpeg`, then `make install-gen` (training) and `make install-sim` (simulator)
- [ ] Training shell: `source .venv/bin/activate`. Simulator shell: `source scripts/sim_env.sh`

## 2. Datasets

| Dataset | Episodes | Frames | Bin orders | Collection seed | Revision |
|---|---|---|---|---|---|
| `PhysicalTIIPM/colorsort_sm_v1` | 89 | 216,831 | layout v1, 0-4 | 4001 | 5dc029d3351dfca9176180b59bcfe3d5ad306d52 |
| `PhysicalTIIPM/colorsort_sm_v2` | 107 | 262,114 | layout v2, 20 orders | 6001 | 4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2 |
| `PhysicalTIIPM/colorsort_sm_v3_id2` | 22 | 53,204 | layout v2, order 2 | 7002 | e49c26e3fc982a25dcad453d18042bd341179b82 |
| `colorsort_sm_v3` = v2 + v3_id2 | 129 | 315,318 | layout v2, 21 orders | | rebuilt by `merge_v3.py` |

- [ ] Download v2:
  `hf download PhysicalTIIPM/colorsort_sm_v2 --repo-type dataset --revision 4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2 --local-dir datasets/PhysicalTIIPM/colorsort_sm_v2`
- [ ] Check the bin orders: `python A_tools/scan_bin_perms.py datasets/PhysicalTIIPM/colorsort_sm_v2 --layout v2`
- [ ] Download the extra order 2 episodes:
  `hf download PhysicalTIIPM/colorsort_sm_v3_id2 --repo-type dataset --revision e49c26e3fc982a25dcad453d18042bd341179b82 --local-dir datasets/PhysicalTIIPM/colorsort_sm_v3_id2`

These episodes were recorded with (simulator shell; not needed after the download):

```bash
ADV_LAYOUT=v2 ADV_PERMS=2 python -u scripts/datagen/generate.py --task HCIS-ColorSorting-SingleArm-v0 \
  --num_envs 8 --num_demos 32 --seed 7002 --headless --enable_cameras \
  --record --use_lerobot_recorder --lerobot_dataset_repo_id PhysicalTIIPM/colorsort_sm_v3_id2
```

- [ ] Merge (training shell): `python C_analysis/merge_v3.py`, which must end with `PASS`

Collection commands for v1 and v2 are in `docs/data_log.md`.

## 3. Training

ACT, chunk 100, ResNet-18, lr 1e-5, batch 8, seed 1000, 102,000 steps, no image augmentation. Inputs: joint state,
front camera, wrist camera.

- [ ] v2: `DATA=colorsort_sm_v2 JOB=colorsort_act_v2 STEPS=102000 SAVE_FREQ=34000 bash C_analysis/run_train.sh train`
- [ ] v3: `DATA=colorsort_sm_v3 JOB=colorsort_act_v3 STEPS=102000 SAVE_FREQ=34000 bash C_analysis/run_train.sh train`
- [ ] v2 with bin coordinates (diagnostic): `bash C_analysis/run_a.sh check`, then `bash C_analysis/run_a.sh full`
  (downloads v2, trains, and runs the three tests)

Trained checkpoints on Hugging Face:

| Model | Repository | Revision |
|---|---|---|
| v2, 102K | `PhysicalTIIPM/colorsort_act_v2_102k` | 9c283fdd387bf16d4995a56972237f1bc4405bbc |
| v3, 102K | `PhysicalTIIPM/colorsort_act_v3_102k` | 04852bd0fc23405cc0f4f84f32bd60fe3769a68c |
| v2 with bin coordinates, 102K | `PhysicalTIIPM/colorsort_act_v2_binpos_102k` | 8c9a4f6a769bd01eca59a989c55c542cc76bb2e0 |

## 4. Evaluation protocol

- Success: all three blocks inside the bin of their own color, checked by the environment.
- 20 episodes per test, 4 parallel envs, seed 42. The policy executes 100 actions per inference.
- Bin position jitter x +/-2 cm, y +/-1 cm.

| Test | Eval file (`eval_advanced/`) | Bin orders |
|---|---|---|
| `v2_seen` | `color_sorting_v2_eval.py` | the 20 training orders |
| `v2_heldout` | `color_sorting_v2_heldout_eval.py` | 23 |
| `v2_heldout_all` | `color_sorting_v2_heldout_all_eval.py` | 2, 10, 13, 23 (order 2 is a training order for v3) |

- [ ] Simulator shell, once per test:

```bash
HORIZON=100 LABEL=colorsort_act_v3_102k \
CKPT=outputs/train/colorsort_act_v3/checkpoints/102000/pretrained_model \
bash C_analysis/run_adv.sh v2_heldout
```

- [ ] Do not set `ADV_HOLDOUT` or `ADV_PERMS`; the log must show `holdout=(23, 10, 13, 2)`.
- [ ] Summarize with `C_analysis/adv_summary.py` and compare two models with `C_analysis/adv_compare.py`.

## 5. Expected results

102K checkpoints, horizon 100, code at 55231ac or later.

| Model | seen | held-out id 23 | 4 orders |
|---|---|---|---|
| v2 | 10/20 | 1/20 | 4/20 |
| v3 | 10/20 | 0/20 | 5/20 |
| v2 with bin coordinates | 12/20 | 0/20 | 5/20 |

Details: `C_analysis/results/ADV1`, `ADV2`, `ADV3`, `ADV4`. The initial states should match these logs. Success counts can
still differ, because GPU training and simulation were not checked to be bit-for-bit reproducible.

## 6. Still open

- [ ] Extend the ontology-based verification (`scripts/store.py`) to check bin orders. For now the check is
      `A_tools/scan_bin_perms.py`, outside the ontology.
