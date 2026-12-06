"""E0-b: 比較 V1 訓練資料與 rollout 的夾爪手指寬度分布（檢驗假設 H3）。

H3：模型在空中閉合後，手指寬度接近 0，這是訓練資料裡沒出現過的狀態，
所以模型卡在閉合。若訓練資料中「閉合指令期間」幾乎沒有寬度 < 門檻的 frame，
而 rollout 很常出現，就支持 H3。

手指寬度 = observation.state[7] + observation.state[8]（panda_finger_joint1 + 2，單位 m）
夾爪指令 = action[7]（< 0 閉合，>= 0 張開）

用法（在 repo 根目錄、啟用 .venv 後）：
    python C_analysis/e0b_gripper_width.py \
        --dataset datasets/PhysicalTIIPM/toyblocks_sm_v1 \
        --rollout-csv ~/physicalai26-hw/B_experiment_results/outputs/diagnostics/B1_detailed_20261205_205709.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def load_training(dataset_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    files = sorted(glob.glob(os.path.join(dataset_root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"找不到 parquet：{dataset_root}/data/ 底下沒有檔案。請先執行下載步驟。")
    widths, cmds, eps = [], [], []
    for f in files:
        t = pq.read_table(f, columns=["observation.state", "action", "episode_index"])
        state = np.array(t.column("observation.state").to_pylist(), dtype=np.float64)
        action = np.array(t.column("action").to_pylist(), dtype=np.float64)
        if state.shape[1] != 9 or action.shape[1] != 8:
            raise SystemExit(f"欄位維度不符：state {state.shape}、action {action.shape}，預期 (N,9) 與 (N,8)。")
        widths.append(state[:, 7] + state[:, 8])
        cmds.append(action[:, 7])
        eps.append(np.array(t.column("episode_index").to_pylist()))
    return np.concatenate(widths), np.concatenate(cmds), np.concatenate(eps)


def load_rollout(csv_path: str) -> tuple[np.ndarray, np.ndarray]:
    w, c = [], []
    with open(os.path.expanduser(csv_path), newline="") as fh:
        for row in csv.DictReader(fh):
            if row["gripper_width_m"] == "" or row["gripper_command"] == "":
                continue
            w.append(float(row["gripper_width_m"]))
            c.append(float(row["gripper_command"]))
    return np.array(w), np.array(c)


def summarize(name: str, width: np.ndarray, thr: float) -> list[str]:
    if width.size == 0:
        return [name, "0", "-", "-", "-", "-", "-"]
    p = np.percentile(width, [5, 50, 95])
    return [
        name,
        f"{width.size}",
        f"{width.min():.4f}",
        f"{p[0]:.4f}",
        f"{p[1]:.4f}",
        f"{p[2]:.4f}",
        f"{(width < thr).mean() * 100:.1f}%",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="本機 LeRobot v3 資料集根目錄（含 data/ 與 meta/）")
    ap.add_argument("--rollout-csv", required=True, help="B 的逐步診斷 CSV（含 gripper_width_m、gripper_command）")
    ap.add_argument("--threshold", type=float, default=0.005, help="視為「空夾」的寬度門檻，單位 m（預設 0.005）")
    ap.add_argument("--out", default="C_analysis/outputs/e0b_gripper_width.png")
    args = ap.parse_args()

    tw, tc, te = load_training(args.dataset)
    rw, rc = load_rollout(args.rollout_csv)
    thr = args.threshold

    rows = [
        summarize("訓練｜全部 frames", tw, thr),
        summarize("訓練｜閉合指令中", tw[tc < 0], thr),
        summarize("訓練｜張開指令中", tw[tc >= 0], thr),
        summarize("Rollout｜全部 steps", rw, thr),
        summarize("Rollout｜閉合指令中", rw[rc < 0], thr),
    ]
    header = ["資料", "筆數", "最小", "P5", "中位數", "P95", f"< {thr} m 比例"]
    print(f"訓練資料：{len(np.unique(te))} episodes、{tw.size} frames")
    print(f"門檻：寬度 < {thr} m 視為空夾\n")
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    for r in [header] + rows:
        print("  ".join(str(x).ljust(widths[i] + 2) for i, x in enumerate(r)))

    # 每個訓練 episode 在閉合期間的最小寬度：看是不是每一筆都「真的夾到東西」
    per_ep = [tw[(te == e) & (tc < 0)].min() for e in np.unique(te) if ((te == e) & (tc < 0)).any()]
    if per_ep:
        print(f"\n訓練每個 episode 閉合期間的最小寬度：最小 {min(per_ep):.4f} m、最大 {max(per_ep):.4f} m")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 0.08, 81)
    ax.hist(tw[tc < 0], bins=bins, alpha=0.6, density=True, label="Training (V1), close command")
    ax.hist(rw[rc < 0], bins=bins, alpha=0.6, density=True, label="Rollout (B1-D), close command")
    ax.axvline(thr, color="k", ls="--", lw=1, label=f"threshold {thr} m")
    ax.set_xlabel("Finger width (m) = finger_joint1 + finger_joint2")
    ax.set_ylabel("Density")
    ax.set_title("Gripper width while the close command is active")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\n圖已存到 {args.out}")


if __name__ == "__main__":
    main()
