#!/usr/bin/env bash
# E1: in-distribution control + official-eval baseline for the V1 ACT 20K checkpoint.
# Run on the GlowsAI instance, from the repo root, inside the simulator shell (make launch-sim or the
# isaaclab container). Usage:
#   bash C_analysis/run_e1.sh smoke     # 4 episodes in-distribution, checks that everything runs (~10 min)
#   bash C_analysis/run_e1.sh indist    # E1-a: 20 episodes, training (V1) ranges
#   bash C_analysis/run_e1.sh official  # E1-b: 20 episodes, official eval file
# Settings can be overridden, e.g.  NUM_ENVS=1 ROUNDS=10 bash C_analysis/run_e1.sh indist
# For other checkpoints set LABEL so the files are named after the run, e.g.
#   CKPT=checkpoints/toyblocks_act_v2_68k LABEL=E3_68k bash C_analysis/run_e1.sh indist   -> E3_68k_indist_*
set -euo pipefail

CKPT="${CKPT:-checkpoints/toyblocks_act_v1_20k}"   # folder with config.json + model.safetensors
NUM_ENVS="${NUM_ENVS:-4}"                          # parallel envs; every env is traced (env-local coordinates)
ROUNDS="${ROUNDS:-20}"                             # total episodes over all envs
SEED="${SEED:-42}"
STAMP="$(date +%Y%m%d_%H%M%S)"

case "${1:-}" in
  smoke)    TASK="C_analysis/eval/toy_blocks_collection_eval_indist.py"; NAME="E1smoke"; ROUNDS=4 ;;
  indist)   TASK="C_analysis/eval/toy_blocks_collection_eval_indist.py"; NAME="E1a_indist" ;;
  official) TASK="eval/toy_blocks_collection_eval.py";                    NAME="E1b_official" ;;
  *) echo "usage: bash C_analysis/run_e1.sh smoke|indist|official"; exit 2 ;;
esac
if [ -n "${LABEL:-}" ]; then NAME="${LABEL}_$1"; fi

[ -f "$CKPT/config.json" ] && [ -f "$CKPT/model.safetensors" ] || { echo "checkpoint not found in $CKPT"; exit 1; }
mkdir -p outputs/logs
LOG="outputs/logs/${NAME}_${STAMP}.log"
echo "[E1] $NAME  task=$TASK  ckpt=$CKPT  num_envs=$NUM_ENVS  rounds=$ROUNDS  seed=$SEED"
echo "[E1] log -> $LOG"

TRACE_NAME="$NAME" python C_analysis/rollout_trace.py \
  --task="$TASK" \
  --policy_type=lerobot-act \
  --policy_checkpoint_path="$CKPT" \
  --device=cuda --enable_cameras --headless \
  --num_envs="$NUM_ENVS" \
  --eval_rounds="$ROUNDS" \
  --seed="$SEED" 2>&1 | tee "$LOG"

echo
echo "[E1] done. Bring these back to your Mac:"
echo "  $LOG"
echo "  newest outputs/rollout/*.jsonl          (per-episode status, start positions, lighting)"
echo "  outputs/diagnostics/${NAME}_*.csv       (per-step trace of every episode)"
grep -E "Final success rate" "$LOG" || true
