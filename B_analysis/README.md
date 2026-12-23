# B · Diagnosing V1 grasp failures

These exploratory runs tested whether changing inference or training duration could solve the public task with the same [V1 demonstrations](https://huggingface.co/datasets/PhysicalTIIPM/toyblocks_sm_v1). The training configuration recorded no dataset revision. The archive identifies project commit `c167fd01ba2182773e3c1ebc9c0231b60b691536`.

ACT used 25 episodes (60,625 frames), two RGB views, a 9-dimensional state, 8-dimensional actions, ResNet-18, chunk size 100, batch size 8, learning rate 1e-5 and training seed 1000. Training loss fell from 11.244 at step 100 to 0.063 at step 20,000. Evaluation used seed 42, one environment and a 60-second limit.

| Run | Steps | Execution horizon | Complete | Log ID in results/ |
|---|---:|---:|---:|---|
| Baseline | 20K | 100 | 0/3 | 20261205-185628 |
| Baseline with block diagnostics | 20K | 100 | 0/3 | 20261205-195441 |
| B1 | 20K | 25 | 0/3 | 20261205-201517 |
| B2 | 10K | 100 | 0/3 | 20261205-203509 |
| B1 with trace | 20K | 25 | 0/3 | 20261205-205704 |
| B-Final with opening and close filter | 20K | 25 | 0/3 | 20261205-212235 |

B-Final kept the gripper open for three seconds and required 12 consecutive close commands. The repeated runs share a seed and must not be pooled as independent trials. No B3 result was available.

In the first B1 trace, blue rose 29.29 cm while the other two blocks stayed down. This motivated tracking each block separately and checking spatial coverage before collecting additional demonstrations.

![V1 coverage](results/coverage.png)

[Block diagnostics](results/diagnostic_metrics.csv) · [Blue height](results/episode0_blue_height.png) · [XY path](results/episode0_xy.png) · [Closure intervals](results/gripper_close_intervals.png) · [Training loss](results/training_loss.csv)

The JSONL files and diagnostic script variants come from the B experiment backup. CSVs and plots come from the B handoff. The scripts adapt the course rollout and depend on its simulator environment. Use disposable checkpoint copies for historical scripts that may update configuration files. No training data, model weights or optimizer states are included. See [D](../D_analysis/README.md) for later V2 experiments.
