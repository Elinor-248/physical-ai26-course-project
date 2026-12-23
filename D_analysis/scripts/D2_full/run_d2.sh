#!/usr/bin/env bash
# Run from project root inside the simulator shell (GlowsAI).
set -euo pipefail
MODE="${1:-}"; shift || true
case "$MODE" in
  preflight) H=100; SUBSET="${1:-screen}"; PREFLIGHT=1 ;;
  run) H="${1:?100|50|25|10}"; SUBSET="${2:-screen}"; PREFLIGHT=0 ;;
  *) echo "Usage: bash D_analysis/scripts/D2_full/run_d2.sh preflight [screen|full] | run {100|50|25|10} [screen|full]"; exit 2 ;;
esac
case "$H" in 100|50|25|10) ;; *) echo "Invalid horizon $H"; exit 2;; esac
case "$SUBSET" in screen) ROUNDS=8;; full) ROUNDS=20;; *) echo "Invalid subset"; exit 2;; esac
NUM_ENVS="${NUM_ENVS:-4}"
case "$NUM_ENVS" in 1|2|4) ;; *) echo "NUM_ENVS must be 1, 2 or 4"; exit 2;; esac
CKPT="${CKPT:-checkpoints/toyblocks_act_v2_68k}"
MANIFEST="D_analysis/scripts/D2_full/D2_scene_manifest.json"
RUNS="outputs/D2_full/runs"
mkdir -p "$RUNS"
STAMP="$(date +%Y%m%d_%H%M%S)_$$"
if [ "$PREFLIGHT" = 1 ]; then
  NAME="D2_${SUBSET}_preflight_$STAMP"
  EVAL_CKPT="$CKPT"
  FLAGS=(--replay_preflight)
else
  [ -f "$CKPT/config.json" ] && [ -f "$CKPT/model.safetensors" ] || { echo "Checkpoint missing: $CKPT"; exit 1; }
  # Upstream C rollout may strip legacy-incompatible config keys. Make a disposable
  # complete copy so original config, processors and model weights remain untouched.
  TMP_CKPT="$(mktemp -d)"
  trap 'rm -rf -- "$TMP_CKPT"' EXIT
  cp -aL "$CKPT/." "$TMP_CKPT/"
  EVAL_CKPT="$TMP_CKPT"
  NAME="D2_${SUBSET}_h${H}_$STAMP"
  FLAGS=()
fi
DIR="$RUNS/$NAME"
echo "D2 $MODE | subset=$SUBSET | horizon=$H | num_envs=$NUM_ENVS | rounds=$ROUNDS"
python -u D_analysis/scripts/D2_full/rollout_replay.py \
  --task=eval/toy_blocks_collection_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path="$EVAL_CKPT" --checkpoint_origin="$CKPT" \
  --policy_action_horizon="$H" --device=cuda --enable_cameras --headless \
  --num_envs="$NUM_ENVS" --eval_rounds="$ROUNDS" --seed=42 \
  --replay_manifest="$MANIFEST" --replay_subset="$SUBSET" --replay_run_dir="$DIR" \
  "${FLAGS[@]}" 2>&1 | tee "$RUNS/$NAME.log"
if [ "$PREFLIGHT" = 1 ]; then
  grep -q 'PREFLIGHT PASS' "$RUNS/$NAME.log" || { echo "Preflight not confirmed"; exit 1; }
else
  python D_analysis/scripts/D2_full/summarize_d2.py --manifest "$MANIFEST" "$DIR"
fi
echo "Saved: $DIR and $RUNS/$NAME.log"
