#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=outputs/D2_full
mkdir -p "$out/runs"
exec 9>"$out/lock"
flock -n 9 || { echo 'D2 already running'; exit 1; }
export NUM_ENVS=4 CKPT=checkpoints/toyblocks_act_v2_68k
test -s "$CKPT/model.safetensors" || { echo "Missing $CKPT/model.safetensors"; exit 1; }
python D_analysis/scripts/D2_full/test_d2.py
python D_analysis/scripts/D2_full/report.py check
dirs=()
for h in 100 50 25 10; do
    marker="$out/h$h.done"
    if [[ ! -s "$marker" ]]; then
        echo "Launching h=$h (20 episodes)"
        bash D_analysis/scripts/D2_full/run_d2.sh run "$h" full | tee "$out/h$h.console"
        dir=$(awk '/^Saved: outputs\/D2_full\/runs\//{print $2}' "$out/h$h.console" | tail -1)
        [[ "$dir" == "$out/runs/D2_full_h${h}_"* && -s "$dir/episode_metrics.csv" ]]
        echo "$dir" > "$marker.tmp"
        mv "$marker.tmp" "$marker"
    fi
    dir=$(cat "$marker")
    echo "Using $dir"
    dirs+=("$dir")
done
python D_analysis/scripts/D2_full/summarize_d2.py "${dirs[@]}" --comparison-out "$out/comparison.csv"
python D_analysis/scripts/D2_full/report.py "${dirs[@]}"
echo "D2 COMPLETE: outputs/D2_full/report.md and outputs/D2_full_results.zip"
