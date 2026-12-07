"""E0-d：比較「訓練示範」與「rollout」每一次夾取的細節，找出夾取在哪一步出錯。

對每一次「持續閉合」（夾爪閉合指令連續 >= 0.5 秒）計算：
  t_close     閉合開始的時間（s）                         -> 是否太早閉合？
  xy_cm       閉合時夾爪與最近積木的水平距離（cm）           -> 是否對準？
  dz_cm       閉合時夾爪高度減積木高度（cm）                 -> 是否降到適當高度？
  width_mm    閉合 0.5 秒後的手指寬度（mm）                  -> 是否抓空（約 0）？
  lift_cm     閉合期間該積木的最大抬升（cm，相對閉合當下）     -> 是否有效抓取？
  speed_cms   閉合前 0.5 秒夾爪的平均移動速度（cm/s）         -> 是否移動太快？（次要）

夾爪位置：rollout 用模擬器記錄的雙指中點；訓練示範沒有夾爪座標，以 Franka 正向運動學
（官方 modified DH 參數）由 observation.state 的 7 個關節角度算出同一個點（環境內座標）。
已用 rollout 資料驗證：FK 與模擬器位置的平均偏差 < 0.2 cm。

Gate 1 自我檢查（A 在試錄後執行，可在 GlowsAI 實例上直接跑）：
  python C_analysis/e0d_grasp_analysis.py \
    --dataset datasets/PhysicalTIIPM/toyblocks_sm_v1 \
    --compare-dataset V2-trial datasets/PhysicalTIIPM/toyblocks_sm_v2 --gate1

用法（repo 根目錄、啟用 .venv）：
  python C_analysis/e0d_grasp_analysis.py \
    --dataset datasets/PhysicalTIIPM/toyblocks_sm_v1 \
    --rollout E1-a ~/physicalai26-hw/E1_results/E1a_indist_20261206_140704.csv \
    --rollout E1-b ~/physicalai26-hw/E1_results/E1b_official_20261206_143647.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

COLORS = ("green", "blue", "red")
MIN_CLOSE_S = 0.5
FPS = 60.0

# ---- Franka Panda forward kinematics (modified DH, Franka documentation) ----
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]
FLANGE_TO_FINGER_ORIGIN = 0.107 + 0.0584   # flange + panda_hand -> finger body origin
BASE_POS = np.array([3.3, 0.35, 0.28])     # robot base, env-local (rollout log header)
BASE_YAW = np.pi / 2                       # base quaternion (0.707, 0, 0, 0.707)


def _mdh(a, d, alpha, theta):
    n = theta.shape[0]
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    T = np.zeros((n, 4, 4))
    T[:, 3, 3] = 1
    T[:, 0, 0], T[:, 0, 1], T[:, 0, 3] = ct, -st, a
    T[:, 1, 0], T[:, 1, 1], T[:, 1, 2], T[:, 1, 3] = st * ca, ct * ca, -sa, -sa * d
    T[:, 2, 0], T[:, 2, 1], T[:, 2, 2], T[:, 2, 3] = st * sa, ct * sa, ca, ca * d
    return T


def fk_gripper(q: np.ndarray) -> np.ndarray:
    n = len(q)
    T = np.tile(np.eye(4), (n, 1, 1))
    for i, (a, d, al) in enumerate(DH):
        T = T @ _mdh(a, d, al, q[:, i])
    T = T @ _mdh(0, FLANGE_TO_FINGER_ORIGIN, 0, np.zeros(n))
    c, s = np.cos(BASE_YAW), np.sin(BASE_YAW)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return T[:, :3, 3] @ R.T + BASE_POS


# ---- loading: every episode becomes a dict of numpy arrays -------------------
def load_training(root: str) -> list[dict]:
    files = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"找不到 parquet：{root}/data/")
    cols = ["observation.state", "action", "episode_index", "frame_index"] + [f"object_position.{c}_block" for c in COLORS]
    eps = []
    for f in files:
        t = pq.read_table(f, columns=cols)
        state = np.array(t.column("observation.state").to_pylist())
        action = np.array(t.column("action").to_pylist())
        ep = np.array(t.column("episode_index").to_pylist())
        fr = np.array(t.column("frame_index").to_pylist())
        blocks = {c: np.array(t.column(f"object_position.{c}_block").to_pylist()) for c in COLORS}
        for e in np.unique(ep):
            m = ep == e
            order = np.argsort(fr[m])
            eps.append({
                "t": fr[m][order] / FPS,
                "grip": fk_gripper(state[m][order][:, :7]),
                "width": state[m][order][:, 7] + state[m][order][:, 8],
                "cmd": action[m][order][:, 7],
                **{c: blocks[c][m][order] for c in COLORS},
            })
    return eps


def load_rollout(path: str) -> list[dict]:
    by_ep: dict[str, list[dict]] = {}
    with open(os.path.expanduser(path), newline="") as fh:
        for row in csv.DictReader(fh):
            by_ep.setdefault(row["episode"], []).append(row)
    eps = []
    for rows in by_ep.values():
        rows.sort(key=lambda r: float(r["step"]))
        f = lambda k: np.array([float(r[k]) for r in rows])
        eps.append({
            "t": f("time_s"),
            "grip": np.stack([f("gripper_x"), f("gripper_y"), f("gripper_z")], 1),
            "width": f("gripper_width_m"),
            "cmd": f("gripper_command"),
            **{c: np.stack([f(f"{c}_x"), f(f"{c}_y"), f(f"{c}_z")], 1) for c in COLORS},
        })
    return eps


# ---- per-grasp metrics ---------------------------------------------------------
def close_segments(t: np.ndarray, cmd: np.ndarray) -> list[tuple[int, int]]:
    segs, start = [], None
    for i, c in enumerate(cmd < 0):
        if c and start is None:
            start = i
        if (not c or i == len(cmd) - 1) and start is not None:
            end = i if not c else i + 1
            if t[end - 1] - t[start] >= MIN_CLOSE_S:
                segs.append((start, end))
            start = None
    return segs


def grasps(ep: dict) -> list[dict]:
    t, g = ep["t"], ep["grip"]
    out = []
    for k, (s, e) in enumerate(close_segments(t, ep["cmd"])):
        xy = {c: np.linalg.norm(g[s, :2] - ep[c][s, :2]) for c in COLORS}
        target = min(xy, key=xy.get)
        b = ep[target]
        after = np.searchsorted(t, t[s] + 0.5)
        before = max(0, np.searchsorted(t, t[s] - 0.5))
        speed = np.linalg.norm(g[s] - g[before]) / max(t[s] - t[before], 1e-6)
        out.append({
            "k": k,
            "t_close": t[s],
            "target": target,
            "xy_cm": xy[target] * 100,
            "dz_cm": (g[s, 2] - b[s, 2]) * 100,
            "width_mm": ep["width"][min(after, e - 1)] * 1000,
            "lift_cm": (b[s:e, 2].max() - b[s, 2]) * 100,
            "speed_cms": speed * 100,
        })
    return out


def med_iqr(v: list[float]) -> str:
    if not v:
        return "-"
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    return f"{q2:.1f} [{q1:.1f}, {q3:.1f}]"


def gate1(base_all: list[dict], new_first: list[dict], new_all: list[dict], n_eps: int, label: str) -> None:
    """Gate 1（示範品質）：新示範要「更多樣，但夾取精準度不下降」。條件同規格文件。"""
    med = lambda gs, k: float(np.median([g[k] for g in gs])) if gs else float("nan")
    t_first = [g["t_close"] for g in new_first]
    checks = [
        ("第一次閉合時間有分散（標準差 > 0.2 s）", float(np.std(t_first)) if t_first else 0.0, lambda v: v > 0.2, "{:.2f} s"),
        ("閉合時水平距離中位數 <= 1.5 cm", med(new_all, "xy_cm"), lambda v: v <= 1.5, "{:.2f} cm"),
        ("閉合時高度差與 V1 相差 <= 1 cm", abs(med(new_all, "dz_cm") - med(base_all, "dz_cm")), lambda v: v <= 1.0, "{:.2f} cm"),
        ("全部閉合 0.5 s 後寬度 > 25 mm", min((g["width_mm"] for g in new_all), default=0.0), lambda v: v > 25, "最小 {:.1f} mm"),
        ("全部積木抬升 >= 20 cm", min((g["lift_cm"] for g in new_all), default=0.0), lambda v: v >= 20, "最小 {:.1f} cm"),
        ("每回合剛好 3 次夾取", len(new_all) / max(n_eps, 1), lambda v: abs(v - 3) < 1e-9, "平均 {:.2f} 次"),
    ]
    print(f"\n== Gate 1：{label}（{n_eps} 回合，基準 = 訓練示範 V1）==")
    ok_all = True
    for name, val, ok, fmt in checks:
        ok = bool(ok(val))
        ok_all &= ok
        print(f"  {'通過  ' if ok else '未通過'}  {name}：{fmt.format(val)}")
    print("  結果：" + ("全部通過，可以進入正式蒐集" if ok_all else "有未通過項目，先調整參數再試錄（見規格文件 Gate 1）"))
    print("  另需人工確認：抽 3 筆用 LeRobot 視覺化工具，看得到手臂先偏開、再對準。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--compare-dataset", nargs=2, action="append", metavar=("LABEL", "ROOT"), default=[],
                    help="另一個本機 LeRobot 資料集（例如 V2 試錄），與 --dataset 並排比較；LABEL 請用英文（圖表字型不支援中文）")
    ap.add_argument("--gate1", action="store_true",
                    help="以 --dataset 為基準，對最後一個 --compare-dataset 逐項判斷 Gate 1 通過與否")
    ap.add_argument("--rollout", nargs=2, action="append", metavar=("LABEL", "CSV"), default=[])
    ap.add_argument("--out-dir", default="C_analysis/outputs")
    args = ap.parse_args()

    groups = {"訓練示範 V1": load_training(args.dataset)}
    for label, root in args.compare_dataset:
        groups[label] = load_training(root)
    for label, path in args.rollout:
        groups[label] = load_rollout(path)

    os.makedirs(args.out_dir, exist_ok=True)
    seg_rows, first, every = [], {}, {}
    for label, eps in groups.items():
        first[label], every[label] = [], []
        for i, ep in enumerate(eps):
            gs = grasps(ep)
            for g in gs:
                seg_rows.append({"group": label, "episode": i, **g})
            every[label] += gs
            if gs:
                first[label].append(gs[0])

    metrics = [("t_close", "第一次持續閉合時間 (s)"), ("xy_cm", "閉合時水平距離 (cm)"), ("dz_cm", "閉合時高度差 (cm)"),
               ("width_mm", "閉合 0.5 s 後寬度 (mm)"), ("lift_cm", "閉合期間積木抬升 (cm)"), ("speed_cms", "閉合前速度 (cm/s)")]
    labels = list(groups)
    for title, data in (("每回合第一次夾取", first), ("所有夾取", every)):
        print(f"\n== {title}：中位數 [第 1 四分位, 第 3 四分位] ==")
        rows = [["指標", *labels]]
        rows.append(["回合 / 夾取次數", *[f"{len(groups[l])} / {len(data[l])}" for l in labels]])
        for key, name in metrics:
            rows.append([name, *[med_iqr([g[key] for g in data[l]]) for l in labels]])
        rows.append(["寬度 < 5 mm 比例（空夾）", *[f"{np.mean([g['width_mm'] < 5 for g in data[l]]) * 100:.0f}%" if data[l] else "-" for l in labels]])
        rows.append(["抬升 >= 5 cm 比例", *[f"{np.mean([g['lift_cm'] >= 5 for g in data[l]]) * 100:.0f}%" if data[l] else "-" for l in labels]])
        rows.append(["目標積木 g/b/r", *["/".join(str(sum(g['target'] == c for g in data[l])) for c in COLORS) for l in labels]])
        w = [max(len(str(r[i])) for r in rows) + 2 for i in range(len(rows[0]))]
        for r in rows:
            print("".join(str(x).ljust(w[i]) for i, x in enumerate(r)))

    if args.gate1:
        if not args.compare_dataset:
            raise SystemExit("--gate1 需要搭配 --compare-dataset")
        gate1(every["訓練示範 V1"], first[args.compare_dataset[-1][0]], every[args.compare_dataset[-1][0]],
              len(groups[args.compare_dataset[-1][0]]), args.compare_dataset[-1][0])

    seg_path = os.path.join(args.out_dir, "e0d_grasps.csv")
    with open(seg_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(seg_rows[0]))
        wr.writeheader()
        wr.writerows(seg_rows)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, (key, name) in zip(axes, metrics[:5]):
        ax.boxplot([[g[key] for g in first[l]] or [np.nan] for l in labels], showfliers=True)
        ax.set_xticks(range(1, len(labels) + 1), ["V1 demo" if l.startswith("訓練") else l for l in labels])
        ax.set_title({"t_close": "First close time (s)", "xy_cm": "XY distance at close (cm)",
                      "dz_cm": "Height above block (cm)", "width_mm": "Width 0.5 s after (mm)",
                      "lift_cm": "Block lift during close (cm)"}[key], fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("First sustained close per episode: training demos vs rollouts")
    fig.tight_layout()
    fig_path = os.path.join(args.out_dir, "e0d_first_grasp.png")
    fig.savefig(fig_path, dpi=150)
    print(f"\n每次夾取的明細：{seg_path}\n圖：{fig_path}")


if __name__ == "__main__":
    main()
