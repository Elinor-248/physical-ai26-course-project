#!/usr/bin/env bash
# V2 training: ACT on V1 + V2 (merged), same settings as B's V1 model except the dataset and the step count.
# Run on the GlowsAI instance, from the repo root, in the general environment (source .venv/bin/activate),
# inside tmux. Usage:
#   bash C_analysis/run_train.sh train                 # start training (about 3 h for 68K steps on an RTX 4090)
#   bash C_analysis/run_train.sh status                # latest logged step, loss and saved checkpoints
#   bash C_analysis/run_train.sh upload 020000 toyblocks_act_v2_20k   # push one checkpoint to the Hub
# Overrides, e.g.  STEPS=40000 bash C_analysis/run_train.sh train
#
# V1 settings (B_experiment_results/models/ACT_20K/train_config.json): policy act with its defaults
# (chunk_size 100, n_action_steps 100, resnet18 ImageNet, lr 1e-5, weight decay 1e-4), batch 8, seed 1000,
# num_workers 4, no image augmentation. Changed here: dataset, steps 20000 -> 68000, save_freq 5000 -> 20000.
set -euo pipefail

HF_ORG="PhysicalTIIPM"
DATA="${DATA:-toyblocks_sm_v2_combined}"
STEPS="${STEPS:-68000}"
SAVE_FREQ="${SAVE_FREQ:-20000}"
JOB="${JOB:-toyblocks_act_v2_68k}"
OUT="outputs/train/$JOB"

case "${1:-}" in
  train)
    [ -f "datasets/$HF_ORG/$DATA/meta/info.json" ] || { echo "merged dataset not found: datasets/$HF_ORG/$DATA (run C_analysis/merge_v2.py first)"; exit 1; }
    if [ -e "$OUT" ]; then echo "$OUT already exists; lerobot-train refuses to overwrite it. Use another JOB=... or move it."; exit 1; fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "no GPU visible"; exit 1; }
    mkdir -p outputs/logs
    LOG="outputs/logs/train_${JOB}_$(date +%Y%m%d_%H%M%S).log"
    echo "[train] $JOB  data=$HF_ORG/$DATA  steps=$STEPS  save_freq=$SAVE_FREQ"
    echo "[train] log -> $LOG"
    PYTHONUNBUFFERED=1 lerobot-train \
      --dataset.repo_id="$HF_ORG/$DATA" \
      --dataset.root="datasets/$HF_ORG/$DATA" \
      --policy.type=act \
      --policy.device=cuda \
      --policy.push_to_hub=false \
      --batch_size=8 \
      --steps="$STEPS" \
      --save_freq="$SAVE_FREQ" \
      --log_freq=100 \
      --seed=1000 \
      --num_workers=4 \
      --wandb.enable=false \
      --output_dir="$OUT" \
      --job_name="$JOB" 2>&1 | tee "$LOG"
    echo "[train] done. Checkpoints:"; ls "$OUT/checkpoints"
    ;;
  status)
    LOG="$(ls -t outputs/logs/train_${JOB}_*.log 2>/dev/null | head -1)"
    [ -n "$LOG" ] || { echo "no training log yet"; exit 1; }
    echo "log: $LOG"
    grep -E "num_episodes|step:" "$LOG" | tail -3 || echo "(no step lines yet: still loading data)"
    echo "(seconds per step = updt_s + data_s; remaining time = (STEPS - step) x that)"
    echo "checkpoints: $(ls "$OUT/checkpoints" 2>/dev/null | grep -v last | tr '\n' ' ')"
    ;;
  upload)
    STEP="${2:?which checkpoint, e.g. 020000}"; REPO="${3:?model repo name, e.g. toyblocks_act_v2_20k}"
    SRC="$OUT/checkpoints/$STEP/pretrained_model"
    [ -f "$SRC/model.safetensors" ] || { echo "not found: $SRC"; exit 1; }
    hf upload "$HF_ORG/$REPO" "$SRC" --repo-type model
    echo "uploaded $SRC -> $HF_ORG/$REPO"
    ;;
  *) echo "usage: bash C_analysis/run_train.sh train | status | upload <step> <repo>"; exit 2 ;;
esac
