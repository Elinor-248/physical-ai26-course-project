"""E0-c: 把 rollout 的夾爪軌跡疊在積木的「訓練區域」與「評估區域」上（檢驗假設 H1、H2）。

H1：位置分布偏移，模型沒學會到評估位置抓積木。
H2：模型記住的是「固定排列與順序」（state machine 先夾綠色，綠色在訓練時永遠在左上），
    所以會先跑去綠色積木的「訓練位置」閉合，而不是綠色積木的實際位置。

區域來源：
  訓練區域 = packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py
             的 init_state.pos ± pose_ranges（±0.05 m）
  評估區域 = eval/toy_blocks_collection_eval.py 的 init_state.pos ± pose_ranges（±0.03 m）

用法（在 repo 根目錄、啟用 .venv 後）：
    python C_analysis/e0c_trajectory_overlay.py \
        --rollout-csv ~/physicalai26-hw/B_experiment_results/outputs/diagnostics/B1_detailed_20261205_205709.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COLORS = {"green": "tab:green", "blue": "tab:blue", "red": "tab:red"}
TRAIN = {"green": (3.25, 0.95, 0.05), "blue": (3.40, 0.80, 0.05), "red": (3.50, 0.90, 0.05)}
EVAL = {"green": (3.45, 0.82, 0.03), "blue": (3.33, 0.82, 0.03), "red": (3.39, 0.72, 0.03)}


def load(csv_path: str) -> dict[int, list[dict[str, float]]]:
    eps: dict[int, list[dict[str, float]]] = defaultdict(list)
    with open(os.path.expanduser(csv_path), newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                eps[int(row["episode"])].append({k: float(v) for k, v in row.items() if v != ""})
            except ValueError:
                continue
    for e in eps:
        eps[e].sort(key=lambda r: r["step"])
    return eps


def in_box(x: float, y: float, box: tuple[float, float, float]) -> bool:
    cx, cy, h = box
    return abs(x - cx) <= h and abs(y - cy) <= h


def region_name(x: float, y: float) -> str:
    hits = [f"{c} 訓練區" for c, b in TRAIN.items() if in_box(x, y, b)]
    hits += [f"{c} 評估區" for c, b in EVAL.items() if in_box(x, y, b)]
    return "、".join(hits) if hits else "不在任何區域"


def first_sustained_close(rows: list[dict[str, float]], min_s: float) -> dict[str, float] | None:
    """第一次「持續閉合至少 min_s 秒」的起點；忽略開頭零星的閉合雜訊。"""
    start = None
    for r in rows:
        if r["gripper_command"] < 0:
            if start is None:
                start = r
            if r["time_s"] - start["time_s"] >= min_s:
                return start
        else:
            start = None
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollout-csv", required=True, help="B 的逐步診斷 CSV")
    ap.add_argument("--seconds", type=float, default=10.0, help="畫出前幾秒的軌跡（預設 10）")
    ap.add_argument("--min-close-s", type=float, default=0.5, help="閉合需持續幾秒才算數（預設 0.5，過濾雜訊）")
    ap.add_argument("--episodes", default="", help="只畫指定回合，例如 0,1,2（預設全部，每列 5 張）")
    ap.add_argument("--label", default="B1-D", help="圖標題用的實驗名稱")
    ap.add_argument("--out", default="C_analysis/outputs/e0c_trajectory_overlay.png")
    args = ap.parse_args()

    eps = load(args.rollout_csv)
    if args.episodes:
        keep = {int(x) for x in args.episodes.split(",")}
        eps = {e: r for e, r in eps.items() if e in keep}
    ncols = min(5, len(eps))
    nrows = math.ceil(len(eps) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5 * nrows), squeeze=False)
    for ax in axes.flat[len(eps):]:
        ax.axis("off")
    print(f"{'回合':<4} {'持續閉合起點(s)':<14} {'閉合點 XY':<20} {'閉合點所在區域':<24} {'整場夾爪 XY 中位數':<20}")
    for ax, (e, rows) in zip(axes.flat, sorted(eps.items())):
        # 區域框：實線 = 訓練，虛線 = 評估
        for c in COLORS:
            for boxes, ls in ((TRAIN, "-"), (EVAL, "--")):
                cx, cy, h = boxes[c]
                ax.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec=COLORS[c], ls=ls, lw=1.5))
            # 該回合積木實際初始位置
            first = rows[0]
            ax.plot(first[f"{c}_x"], first[f"{c}_y"], "s", ms=11, color=COLORS[c], mec="k")

        xs = [r["gripper_x"] for r in rows]
        ys = [r["gripper_y"] for r in rows]
        early = [r for r in rows if r["time_s"] <= args.seconds]
        ax.plot(xs, ys, color="0.75", lw=0.8, label="full episode")
        ax.plot([r["gripper_x"] for r in early], [r["gripper_y"] for r in early], color="k", lw=1.6,
                label=f"first {args.seconds:g} s")
        ax.plot(early[0]["gripper_x"], early[0]["gripper_y"], "o", color="k", ms=6, label="start")

        close = first_sustained_close(rows, args.min_close_s)
        if close:
            ax.plot(close["gripper_x"], close["gripper_y"], "X", color="magenta", ms=14, mec="k",
                    label=f"first sustained close ({close['time_s']:.1f} s)")
        mx = sorted(xs)[len(xs) // 2]
        my = sorted(ys)[len(ys) // 2]
        ax.plot(mx, my, "*", color="orange", ms=14, mec="k", label="median gripper XY")

        ct = f"{close['time_s']:.2f}" if close else "-"
        cxy = f"({close['gripper_x']:.3f}, {close['gripper_y']:.3f})" if close else "-"
        creg = region_name(close["gripper_x"], close["gripper_y"]) if close else "-"
        print(f"{e:<4} {ct:<14} {cxy:<20} {creg:<24} ({mx:.3f}, {my:.3f})")

        ax.set_title(f"{args.label} episode {e}")
        ax.set_xlim(3.12, 3.62)
        ax.set_ylim(0.62, 1.06)
        ax.set_aspect("equal")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Gripper path vs block regions (solid = training region, dashed = eval region, square = block start)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"\n圖已存到 {args.out}")


if __name__ == "__main__":
    main()
