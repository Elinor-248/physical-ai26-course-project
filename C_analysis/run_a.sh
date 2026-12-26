#!/usr/bin/env bash
# Method A: ACT on colorsort_sm_v2 with the bin positions as an extra input. No new recording.
# Run from the repo root on branch advanced_project, inside tmux, in a normal shell (no environment active):
#   bash C_analysis/run_a.sh check    # data + 200 training steps + 4 rollout episodes: finds problems early
#   bash C_analysis/run_a.sh full     # 102,000 steps, then the three v2 tests (20 episodes each), then a tar file
#   bash C_analysis/run_a.sh eval     # only the tests and the tar file (if "full" stopped after training)
# Criterion, fixed before the run: blue correct in at least 8/20 episodes on order 23 (v2: 2/20).
# Seen orders are reported next to it (v2: 10/20).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=colorsort_sm_v2; DATA_A=colorsort_sm_v2_binpos; JOB=colorsort_act_v2_binpos
REV=4eaefe4c28314b003b3bbfa62f3c4e6d15b66ab2
CK="outputs/train/$JOB/checkpoints/102000/pretrained_model"
gen() { ( set +u; source .venv/bin/activate; set -u; export HF_LEROBOT_HOME="$PWD/datasets"; "$@" ); }
sim() { ( set +u; source scripts/sim_env.sh; set -u; "$@" ); }

prepare() {
  grep -q "_rollout_episode_ids" packages/simulator/src/simulator/tasks/color_sorting/color_sorting_env_cfg.py || { echo "Old code: run git pull on advanced_project"; exit 1; }
  grep -q "bin_state_fn" C_analysis/rollout_trace.py || { echo "Copy the new rollout_trace.py into C_analysis/ first"; exit 1; }
  if [ ! -f "datasets/PhysicalTIIPM/$DATA_A/CHECK_PASSED" ]; then
    gen hf download "PhysicalTIIPM/$DATA" --repo-type dataset --revision "$REV" --local-dir "datasets/PhysicalTIIPM/$DATA"
    gen python C_analysis/make_v2_binpos.py
    touch "datasets/PhysicalTIIPM/$DATA_A/CHECK_PASSED"
  fi
}
evaluate() {
  [ -f "$CK/model.safetensors" ] || { echo "No checkpoint at $CK"; exit 1; }
  for mode in v2_heldout v2_seen v2_heldout_all; do
    HORIZON=100 LABEL="${JOB}_102k" CKPT="$CK" sim bash C_analysis/run_adv.sh "$mode"
  done
  git rev-parse HEAD > outputs/run_a_commit.txt; sha256sum "$CK/model.safetensors" >> outputs/run_a_commit.txt
  tar czf advanced_method_a.tgz outputs/run_a_commit.txt outputs/rollout outputs/diagnostics outputs/logs "$CK/config.json" "$CK/train_config.json"
  grep -H "Final success rate" outputs/logs/${JOB}_102k_*.log
  echo "Done: advanced_method_a.tgz"
}

case "${1:-}" in
  check)
    prepare
    T="${JOB}_check_$(date +%H%M%S)"
    DATA="$DATA_A" JOB="$T" STEPS=200 SAVE_FREQ=200 gen bash C_analysis/run_train.sh train
    HORIZON=100 LABEL=binpos_check CKPT="outputs/train/$T/checkpoints/000200/pretrained_model" sim bash C_analysis/run_adv.sh v2_smoke
    LOG="$(ls -t outputs/logs/binpos_check_*.log | head -1)"
    if grep -q "\[BINPOS\]" "$LOG" && grep -q "Final success rate" "$LOG"; then echo "CHECK FINISHED: OK (a success rate of 0 is expected here)"; else echo "CHECK FAILED: see $LOG"; exit 1; fi ;;
  full)
    prepare
    DATA="$DATA_A" JOB="$JOB" STEPS=102000 SAVE_FREQ=34000 gen bash C_analysis/run_train.sh train
    evaluate ;;
  eval) evaluate ;;
  *) echo "usage: bash C_analysis/run_a.sh check|full|eval"; exit 2 ;;
esac
