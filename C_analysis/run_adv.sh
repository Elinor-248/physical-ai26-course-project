#!/usr/bin/env bash
# Advanced Level evaluation (color sorting): run one checkpoint on the seen bin orders or the held-out one.
# Run on the GlowsAI instance, from the repo root, inside the simulator shell (make launch-sim), inside tmux.
# Usage:
#   CKPT=checkpoints/colorsort_act_v1_68k bash C_analysis/run_adv.sh smoke    # 4 episodes, seen orders, checks wiring (~10 min)
#   CKPT=checkpoints/colorsort_act_v1_68k bash C_analysis/run_adv.sh seen     # 20 episodes, bin orders 0-4 (seen in training)
#   CKPT=checkpoints/colorsort_act_v1_68k bash C_analysis/run_adv.sh heldout  # 20 episodes, bin order 5 (never in training)
# A checkpoint straight from training also works, e.g.
#   CKPT=outputs/train/colorsort_act_v1/checkpoints/068000/pretrained_model LABEL=adv_68k bash C_analysis/run_adv.sh seen
# Files are named <LABEL>_<mode>_<time>; LABEL defaults to the checkpoint folder name.
# Settings follow E1/E3: 4 parallel envs, 20 episodes, seed 42. Override with NUM_ENVS=, ROUNDS=, SEED=.
# Afterwards summarize on the Mac with C_analysis/adv_summary.py (the paths to pass are printed at the end).
set -euo pipefail

CKPT="${CKPT:?set CKPT to a folder with config.json + model.safetensors}"
NUM_ENVS="${NUM_ENVS:-4}"
ROUNDS="${ROUNDS:-20}"
SEED="${SEED:-42}"
STAMP="$(date +%Y%m%d_%H%M%S)"

case "${1:-}" in
  smoke)   TASK="eval_advanced/color_sorting_eval.py";         PERMS="0,1,2,3,4"; ROUNDS=4 ;;
  seen)    TASK="eval_advanced/color_sorting_eval.py";         PERMS="0,1,2,3,4" ;;
  heldout) TASK="eval_advanced/color_sorting_heldout_eval.py"; PERMS="5" ;;
  *) echo "usage: CKPT=... bash C_analysis/run_adv.sh smoke|seen|heldout"; exit 2 ;;
esac

# The eval files fix their own bin orders (bin_perms). ADV_PERMS only sets the env-cfg default and the
# "[ADV] permutations=..." line printed at import; set it to the same orders so that line matches the run.
export ADV_PERMS="$PERMS"
export ADV_HOLDOUT=5

[ -f "$CKPT/config.json" ] && [ -f "$CKPT/model.safetensors" ] || { echo "checkpoint not found in $CKPT"; exit 1; }
if [ -z "${LABEL:-}" ]; then
  LABEL="$(basename "$CKPT")"
  [ "$LABEL" = "pretrained_model" ] && LABEL="adv_$(basename "$(dirname "$CKPT")")"
fi
NAME="${LABEL}_$1"

mkdir -p outputs/logs
LOG="outputs/logs/${NAME}_${STAMP}.log"
echo "[ADV] $NAME  task=$TASK  bin_orders=$PERMS  ckpt=$CKPT  num_envs=$NUM_ENVS  rounds=$ROUNDS  seed=$SEED"
echo "[ADV] log -> $LOG"

TRACE_NAME="$NAME" python C_analysis/rollout_trace.py \
  --task="$TASK" \
  --policy_type=lerobot-act \
  --policy_checkpoint_path="$CKPT" \
  --device=cuda --enable_cameras --headless \
  --num_envs="$NUM_ENVS" \
  --eval_rounds="$ROUNDS" \
  --seed="$SEED" 2>&1 | tee "$LOG"

JSONL="$(grep -oE 'outputs/rollout/[0-9-]+\.jsonl' "$LOG" | head -1 || true)"
CSV="$(grep -oE 'outputs/diagnostics/[^ ]+\.csv' "$LOG" | head -1 || true)"
echo
echo "[ADV] done."
grep -E "Final success rate" "$LOG" || echo "[ADV] no final success rate in the log: the run stopped early, check $LOG"
echo "[ADV] files of this run (bring all three back to the Mac):"
echo "  log    $LOG"
echo "  jsonl  ${JSONL:-(not found in log)}"
echo "  csv    ${CSV:-(not found in log)}"
echo "$NAME $JSONL $CSV" >> outputs/logs/adv_runs.txt
echo "[ADV] also appended to outputs/logs/adv_runs.txt (one line per run: name jsonl csv)"
