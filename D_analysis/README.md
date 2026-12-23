# D · How often should ACT replan?

**Historical Entry Level analysis.** These December 18–19 replays predate the team's December 23 update. The original VM commit and effective damping were not captured in the available summaries. Keep these results separate from evaluations under the revised course settings. No updated official score is claimed here.

The [team E3 record](../C_analysis/results/E3/README.md) reports 9/20 for V2 68K on the official evaluation and 11/20 under an alternative reset distribution. The comparisons below use their own 100-step controls. Scene replay does not restore the entire simulation state.

## Results

| Stage | Horizon | Complete | Fail → pass | Pass → fail | Suspected empty closes | Episodes with ≥2 | Median seconds on success |
|---|---:|---:|---:|---:|---:|---:|---:|
| D2 | 100 | 7/20 (35%) | — | — | 61 | 13 | 39.82 |
| D2 | 50 | 15/20 (75%) | 9 | 1 | 12 | 4 | 39.95 |
| D2 | 25 | 0/20 | 0 | 7 | 15 | 0 | — |
| D2 | 10 | 0/20 | 0 | 7 | 16 | 0 | — |
| D3 | 100 | 4/20 (20%) | — | — | 80 | 16 | 39.29 |
| D3 | 50 | 10/20 (50%) | 10 | 4 | 9 | 3 | 43.62 |

![Paired replay outcomes](results/replay.png)

- **D1.** The V2 dataset contains 83 episodes and 204,021 frames. In 23 episodes all three starting positions fell inside the public ranges. The 249 sustained closures all led to lifts under the demonstration diagnostic. This provides little evidence of failed-grasp recovery examples. [Summary](results/D1/summary.json) · [Coverage](results/D1/coverage_and_outcomes.png) · [Training loss](results/D1/entry_act_v2_training_loss.png)
- **D2.** Reuse 20 E3 scenes (seed 42) across four horizons. The 50-step execution window improved completion by 40 percentage points. Both shorter windows failed every task despite fewer empty closes. This was a parameter search. [Task counts](results/D2/task.csv) · [Color diagnostics](results/D2/colors.csv)
- **D3.** Compare 100 and 50 steps on 20 fresh same-distribution scenes (seed 2026). The 30-point gain includes ten new successes and loss of all four baseline successes. Exact two-sided McNemar p = 0.17957 assuming independent pairs. One small sample cannot establish broad generalization. [Task counts](results/D3/task.csv) · [Color diagnostics](results/D3/colors.csv)

Green first-attempt lifts improved from 4/19 to 15/19 in D3. Median horizontal distance at first closure fell from 5.75 to 1.30 cm. No later green lift followed a first miss in either arm (0/15 and 0/4). The evidence favors better initial alignment. Recovery remains unresolved.

## Measurement and provenance

Both stages used four environments and a 60-second limit. Only the execution horizon changed within each comparison. ACT still predicts chunks of 100 actions. The 50-step setting uses the same weights and replans after 50 executed actions. Scene coordinates support replay and diagnostics only.

A sustained closure lasts at least 0.5 s. The nearest block in XY at closure supplies an estimated target. A finger gap below 5 mm at 0.5 s flags a suspected empty close. An attempt counts as a lift at 5 cm rise during closure. Final position estimates box entry, with successful tasks credited for all three blocks. Task success comes directly from evaluation. Blank values indicate unavailable measurements.

D2 and D3 CSVs transcribe the terminal reports from outputs/D2_full/report.md and outputs/D3/report.md. The paired counts permit consistency checks but individual trial identities, D3 sampled scene values and raw traces were unavailable. The D2 manifest is shared across scripts for replay and exclusion checks. Its original planning note predates the replay implementation. The scripts adapt the course and team rollout code. D2 paths were adjusted for this directory layout.

## Resources

The following revisions come from E3. Verify anonymous access before final submission. No new model was trained in D2 or D3.

- [V2 demonstrations at 2b53558](https://huggingface.co/datasets/PhysicalTIIPM/toyblocks_sm_v2_combined/tree/2b53558fc8e6cc0a492c9137d6a438c488f6081d)
- [ACT V2 68K at 0772f06](https://huggingface.co/PhysicalTIIPM/toyblocks_act_v2_68k/tree/0772f06740997da05cc5343df6ffe8929f2638b1)
- [ACT V2 20K comparison at fb14753](https://huggingface.co/PhysicalTIIPM/toyblocks_act_v2_20k/tree/fb147533c92ec3b5f4e406696f69ac09e039c32a)
- [Team repository](https://github.com/Elinor-248/physical-ai26-course-project) · [V1 diagnostics](../B_analysis/README.md)

## Reproduction

Run from the team repository root. The offline checks require Python 3.11 and Matplotlib 3.9 or later. Install NumPy, pandas and PyArrow for D1. The chart script regenerates results/replay.png.

```bash
python D_analysis/scripts/check_results.py
python D_analysis/scripts/D2_full/test_d2.py
python D_analysis/scripts/D3/test_d2.py
```

For D1, place the merged training table at data/file-000.parquet outside version control. SHA-256 of the analyzed file was `666b339727c56ff3dd62c2994d100d269d60a06db5a39931f4cdb1d106f73175`. The scripts use the team's C_analysis/e0d_grasp_analysis.py and three E3 logs.

```bash
mkdir -p outputs/D1
python D_analysis/scripts/D1/analyze_d1.py data/file-000.parquet --sources C_analysis/results/E3 --out outputs/D1
python D_analysis/scripts/D1/prepare_scenarios.py --source C_analysis/results/E3/20261210-064033.jsonl --metrics outputs/D1/rollout_scene_metrics.csv --out outputs/D1/D2_scene_manifest.json
```

For historical replay only, use a clean compatible checkout with the course simulator environment, CUDA and Isaac Sim. The scripts check the public evaluation file against SHA-256 `e14a0997c2c786ecbf1511824ad2f3ed17d164f7793d1e38441e28088ddb0813`. If the check fails, keep the guard intact and label any updated experiment separately. The same file hash alone does not guarantee identical physics. New runs write to outputs/ and use GPU time.

```bash
hf download PhysicalTIIPM/toyblocks_act_v2_68k --revision 0772f06740997da05cc5343df6ffe8929f2638b1 --local-dir checkpoints/toyblocks_act_v2_68k
bash D_analysis/scripts/D2_full/batch.sh
python D_analysis/scripts/D3/batch.py
```
