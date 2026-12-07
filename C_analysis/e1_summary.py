"""E1 彙整：把一或多組 rollout 整理成同一張指標表（完整成功率之外，也看每顆積木、空夾、閉合位置）。

每組 = 一個 rollout log（outputs/rollout/*.jsonl）+ 對應的逐步軌跡 CSV（outputs/diagnostics/*.csv）。
    python C_analysis/e1_summary.py \
        --run E1-a <E1a 的 jsonl> <E1a 的 csv> \
        --run E1-b <E1b 的 jsonl> <E1b 的 csv>

指標定義
- 完整成功率：rollout log 的 status（官方判定）。
- 某色入盒：該回合最後一筆軌跡（is_last）中，積木相對收納盒的位置落在官方 success 範圍內
  （盒子座標系 x -0.1425..0.1332、y -0.0959..0.0932、z 0..0.11 m）。官方判定成功的回合三色都算入盒，
  因為軌跡在 step 之前取樣，最後一顆可能在最後一步才進盒。
- 抬升 >= 5 cm：積木 z 的最大值比第 0.5 秒（積木已從生成高度落到桌面）時高 5 cm 以上。
- 空夾比例：閉合指令（gripper_command < 0）期間，手指寬度 < 0.005 m 的比例。
- 持續閉合：閉合指令連續 >= 0.5 秒的第一個起點。
- 軌跡 CSV 涵蓋的回合數會一併列出；若少於 rollout log 的回合數，該組的軌跡指標只代表部分回合。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict

COLORS = ("green", "blue", "red")
BOX_RANGE = {"x": (-0.1425, 0.1332), "y": (-0.0959, 0.0932), "z": (0.0, 0.11)}
TRAIN = {"green": (3.25, 0.95, 0.05), "blue": (3.40, 0.80, 0.05), "red": (3.50, 0.90, 0.05)}
EVAL = {"green": (3.45, 0.82, 0.03), "blue": (3.33, 0.82, 0.03), "red": (3.39, 0.72, 0.03)}


def quat_rotate_inverse(q: list[float], v: list[float]) -> list[float]:
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, -x / n, -y / n, -z / n  # conjugate
    # v' = q* v q
    tx = 2 * (y * v[2] - z * v[1])
    ty = 2 * (z * v[0] - x * v[2])
    tz = 2 * (x * v[1] - y * v[0])
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]


def in_box(p: list[float], box_pos: list[float], box_rot: list[float]) -> bool:
    off = quat_rotate_inverse(box_rot, [p[i] - box_pos[i] for i in range(3)])
    return all(BOX_RANGE[a][0] < off[i] < BOX_RANGE[a][1] for i, a in enumerate("xyz"))


def region(x: float, y: float) -> str:
    for name, boxes in (("訓練區", TRAIN), ("評估區", EVAL)):
        for c, (cx, cy, h) in boxes.items():
            if abs(x - cx) <= h and abs(y - cy) <= h:
                return f"{c} {name}"
    return "其他"


def load_log(path: str) -> tuple[dict, dict[int, str]]:
    header, status = {}, {}
    with open(os.path.expanduser(path)) as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("type") == "header":
                header = d
            elif d.get("type") == "episode":
                status[int(d["episode"])] = d["status"]
    return header, status


def load_trace(path: str) -> dict[int, list[dict]]:
    eps: dict[int, list[dict]] = defaultdict(list)
    with open(os.path.expanduser(path), newline="") as fh:
        for row in csv.DictReader(fh):
            eps[int(float(row["episode"]))].append(row)
    for rows in eps.values():
        rows.sort(key=lambda r: float(r["step"]))
    return eps


def summarize(label: str, log_path: str, csv_path: str) -> dict[str, str]:
    header, status = load_log(log_path)
    box = header["fixed_objects"]["storage_box"]
    trace = load_trace(csv_path)
    n = len(status)
    succ = sum(s == "succeeded" for s in status.values())

    traced = sorted(e for e in trace if e in status)
    in_box_count = {c: 0 for c in COLORS}
    lifted = {c: 0 for c in COLORS}
    per_ep_in_box = []
    close_w, close_rows = 0, 0
    first_close_t, first_close_reg = [], defaultdict(int)
    for e in traced:
        rows = trace[e]
        last = next((r for r in rows if r.get("is_last") == "1"), rows[-1])
        k = 0
        for c in COLORS:
            p = [float(last[f"{c}_{a}"]) for a in "xyz"]
            ok = status[e] == "succeeded" or in_box(p, box["pos"], box["rot"])
            in_box_count[c] += ok
            k += ok
            # baseline after the blocks have settled: they spawn at z=0.45 and drop onto the table in ~0.1 s
            settled = next((r for r in rows if float(r["time_s"]) >= 0.5), rows[0])
            z0 = float(settled[f"{c}_z"])
            if max(float(r[f"{c}_z"]) for r in rows if float(r["time_s"]) >= 0.5) - z0 >= 0.05:
                lifted[c] += 1
        per_ep_in_box.append(k)
        start = None
        for r in rows:
            cmd = float(r["gripper_command"])
            if cmd < 0:
                close_rows += 1
                close_w += float(r["gripper_width_m"]) < 0.005
                if start is None:
                    start = r
                if start is not False and float(r["time_s"]) - float(start["time_s"]) >= 0.5:
                    first_close_t.append(float(start["time_s"]))
                    first_close_reg[region(float(start["gripper_x"]), float(start["gripper_y"]))] += 1
                    start = False  # found; keep counting the empty-grasp ratio
            elif start is not False:
                start = None

    m = len(traced)
    pct = lambda a, b: f"{a}/{b} ({a / b * 100:.0f}%)" if b else "-"
    out = {
        "回合數（log / 有軌跡）": f"{n} / {m}",
        "完整任務成功率": pct(succ, n),
    }
    for c in COLORS:
        out[f"{c} 入盒（軌跡回合）"] = pct(in_box_count[c], m)
    for c in COLORS:
        out[f"{c} 抬升 >= 5 cm"] = pct(lifted[c], m)
    out["平均每回合入盒數"] = f"{statistics.mean(per_ep_in_box):.2f}" if per_ep_in_box else "-"
    out["閉合期間空夾比例"] = f"{close_w / close_rows * 100:.1f}%" if close_rows else "-"
    out["持續閉合起點（中位數 s）"] = f"{statistics.median(first_close_t):.1f}" if first_close_t else "-"
    out["持續閉合位置分布"] = "；".join(f"{k} {v}" for k, v in sorted(first_close_reg.items(), key=lambda kv: -kv[1])) or "-"
    if m < n:
        print(f"[注意] {label}：軌跡只涵蓋 {m}/{n} 回合，軌跡類指標只代表這些回合。")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "JSONL", "CSV"), required=True)
    ap.add_argument("--csv-out", default="C_analysis/outputs/e1_summary.csv")
    args = ap.parse_args()

    results = {label: summarize(label, j, c) for label, j, c in args.run}
    labels = list(results)
    keys = list(next(iter(results.values())))
    w0 = max(len(k) for k in keys) + 2
    cols = [max(len(label), *(len(results[label][k]) for k in keys)) + 2 for label in labels]
    print("指標".ljust(w0) + "".join(label.ljust(cw) for label, cw in zip(labels, cols)))
    for k in keys:
        print(k.ljust(w0) + "".join(results[label][k].ljust(cw) for label, cw in zip(labels, cols)))

    os.makedirs(os.path.dirname(args.csv_out), exist_ok=True)
    with open(args.csv_out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["metric", *labels])
        for k in keys:
            wr.writerow([k, *(results[label][k] for label in labels)])
    print(f"\n表格已存到 {args.csv_out}")


if __name__ == "__main__":
    main()
