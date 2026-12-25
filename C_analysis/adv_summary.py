"""Advanced Level 彙整：color sorting 的成功率、partial metric（0-3 顆放對）與失敗類型。

每組 = 一個 rollout log（outputs/rollout/*.jsonl）+ 對應的逐步軌跡 CSV（outputs/diagnostics/*.csv），
兩者的路徑在 run_adv.sh 跑完時會印出，也會寫進 outputs/logs/adv_runs.txt。
    python C_analysis/adv_summary.py \
        --run 68k-seen    <jsonl> <csv> \
        --run 68k-heldout <jsonl> <csv> \
        --out C_analysis/results/adv_summary.csv

指標定義
- 完整成功率：rollout log 的 status（環境的官方判定：三顆都在同色箱子裡）。附 Wilson 95% 信賴區間，
  20 回合的區間很寬，比較兩組時要一併看。
- 箱子排列（perm id）：回合開始時三個箱子的 y 座標排序，編號與 color_sorting_env_cfg.py 的 PERMUTATIONS 相同
  （A_tools/scan_bin_perms.py 用的也是同一個方法）。seen 組應只出現 0-4，heldout 組應全是 5，不符會警告。
- 每顆積木的結果（看該回合最後一筆軌跡 is_last）：
    correct     在同色箱子裡（判定範圍與環境的 block_in_bin 相同：箱子座標系內、每邊內縮 1 cm、離箱底 0-10 cm）
    wrong_bin   在別色的箱子裡
    dropped     有抬起來過（z 最高點比 0.5 秒時高 5 cm 以上），但最後不在任何箱子裡
    not_lifted  從沒抬起來（夾取失敗）
  官方判定成功的回合三顆都算 correct：軌跡是在每一步之前取樣，最後一顆可能在最後一步才落進箱子。
- partial metric：每回合 correct 的顆數（0-3），報告平均值與分布。
- wrong_bin 會另外列出放進了哪個顏色的箱子、那個箱子在哪個位置（y=0.60 / 0.80 / 1.00），
  用來判斷模型是看顏色，還是去訓練時常見的位置放。

Layout v1 / v2 由 log 標頭的 eval 檔名自動判斷（檔名含 color_sorting_v2 = v2）。v2 有 4 個格子、24 種排列，
箱子轉 90 度，每回合有小幅偏移，所以排列改用「最近的格子」判斷。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter, defaultdict

COLORS = ("green", "blue", "red")
# Same numbers as color_sorting_env_cfg.py (BIN_SCALE 0.5, 1 cm shrink per side, z 0..0.10 above the bin root).
BIN_SCALE, SHRINK = 0.5, 0.01
BIN_RANGE = {
    "x": (-0.1525 * BIN_SCALE + SHRINK, 0.1432 * BIN_SCALE - SHRINK),
    "y": (-0.1059 * BIN_SCALE + SHRINK, 0.1032 * BIN_SCALE - SHRINK),
    "z": (0.0, 0.10),
}
# Keep in sync with LAYOUTS in color_sorting_env_cfg.py. perm id -> (green slot, blue slot, red slot).
LAYOUTS = {
    "v1": {"rot": (0.707, 0.0, 0.0, 0.707), "slot_y": (0.60, 0.80, 1.00), "held_out": {5}},
    "v2": {"rot": (1.0, 0.0, 0.0, 0.0), "slot_y": (0.63, 0.76, 0.89, 1.02), "held_out": {2, 10, 13, 23}},
}
for _l in LAYOUTS.values():
    _l["perms"] = list(itertools.permutations(range(len(_l["slot_y"])), 3))


def layout_of(eval_file: str) -> str:
    return "v2" if "color_sorting_v2" in eval_file else "v1"


def expected_perms(eval_file: str) -> set[int]:
    lay = LAYOUTS[layout_of(eval_file)]
    if "heldout_all" in eval_file:
        return set(lay["held_out"])
    if "heldout" in eval_file:
        return {5} if layout_of(eval_file) == "v1" else {23}
    return set(range(len(lay["perms"]))) - lay["held_out"]
LIFT_M, SETTLE_S = 0.05, 0.5
OUTCOMES = ("correct", "wrong_bin", "dropped", "not_lifted")


def quat_rotate_inverse(q, v):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, -x / n, -y / n, -z / n  # conjugate
    tx = 2 * (y * v[2] - z * v[1])
    ty = 2 * (z * v[0] - x * v[2])
    tz = 2 * (x * v[1] - y * v[0])
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]


def in_bin(p, bin_pos, rot) -> bool:
    off = quat_rotate_inverse(rot, [p[i] - bin_pos[i] for i in range(3)])
    return all(BIN_RANGE[a][0] < off[i] < BIN_RANGE[a][1] for i, a in enumerate("xyz"))


def perm_id(bins: dict, lay: dict) -> int:
    """Nearest slot of every bin -> permutation id."""
    ys = lay["slot_y"]
    slots = tuple(min(range(len(ys)), key=lambda s: abs(ys[s] - bins[f"{c}_bin"][1])) for c in COLORS)
    return lay["perms"].index(slots)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_rollout(path: str) -> tuple[dict, dict[int, dict]]:
    header, episodes = {}, {}
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "header":
                header = rec
            elif rec.get("type") == "episode" and rec["status"] != "aborted":
                episodes[rec["episode"]] = rec
    return header, episodes


def read_trace(path: str) -> dict[int, list[dict]]:
    rows = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["episode"])].append(row)
    return rows


def block_outcome(color: str, rows: list[dict], bins: dict, rot) -> tuple[str, str | None]:
    last = rows[-1]
    pos = [float(last[f"{color}_{a}"]) for a in "xyz"]
    for other in COLORS:
        if in_bin(pos, bins[f"{other}_bin"], rot):
            return ("correct", None) if other == color else ("wrong_bin", other)
    settle = next((r for r in rows if float(r["time_s"]) >= SETTLE_S), rows[0])
    z0 = float(settle[f"{color}_z"])
    # Only after the block has settled: at reset it spawns above the table and falls, and counting that
    # fall as a lift would report a block that was never grasped as "dropped".
    zmax = max((float(r[f"{color}_z"]) for r in rows if float(r["time_s"]) >= SETTLE_S), default=z0)
    return ("dropped" if zmax - z0 >= LIFT_M else "not_lifted"), None


def summarize(label: str, jsonl: str, trace: str) -> tuple[dict, list[dict]]:
    header, episodes = read_rollout(jsonl)
    traces = read_trace(trace)
    eval_file = str(header.get("eval_file", ""))
    lay = LAYOUTS[layout_of(eval_file)]

    per_episode = []
    for ep, rec in sorted(episodes.items()):
        objs = rec["factors"]["object_position"]
        bins = {f"{c}_bin": objs[f"{c}_bin"] for c in COLORS}
        pid = perm_id(bins, lay)
        succeeded = rec["status"] == "succeeded"
        row = {"run": label, "episode": ep, "perm": pid, "status": rec["status"], "has_trace": ep in traces}
        for c in COLORS:
            if succeeded:
                out, into = "correct", None
            elif ep in traces:
                out, into = block_outcome(c, traces[ep], bins, lay["rot"])
            else:
                out, into = "no_trace", None
            row[c] = out
            if into:
                row[f"{c}_into"] = f"{into} bin (y={lay['slot_y'][lay['perms'][pid][COLORS.index(into)]]:.2f})"
        row["n_correct"] = sum(row[c] == "correct" for c in COLORS)
        per_episode.append(row)

    n = len(per_episode)
    k = sum(r["status"] == "succeeded" for r in per_episode)
    perms = Counter(r["perm"] for r in per_episode)
    warn = []
    unexpected = {p: c for p, c in perms.items() if p not in expected_perms(eval_file)}
    if unexpected:
        warn.append(f"bin orders this eval file should not contain: {unexpected}")
    missing = sum(not r["has_trace"] for r in per_episode)
    if missing:
        warn.append(f"{missing} episode(s) have no trace rows; their block outcomes are unknown")

    traced = [r for r in per_episode if r["has_trace"] or r["status"] == "succeeded"]
    summary = {
        "run": label,
        "eval_file": header.get("eval_file", "?"),
        "checkpoint": header.get("checkpoint", "?"),
        "episodes": n,
        "success": k,
        "ci": wilson(k, n),
        "mean_correct": sum(r["n_correct"] for r in traced) / len(traced) if traced else float("nan"),
        "count_dist": Counter(r["n_correct"] for r in traced),
        "per_color": {c: Counter(r[c] for r in traced) for c in COLORS},
        "per_perm": {p: (sum(r["status"] == "succeeded" for r in per_episode if r["perm"] == p), perms[p]) for p in sorted(perms)},
        "wrong_bin": Counter(f"{c} -> {r[c + '_into']}" for r in traced for c in COLORS if r[c] == "wrong_bin"),
        "warnings": warn,
    }
    return summary, per_episode


def print_summary(s: dict) -> None:
    lo, hi = s["ci"]
    print(f"\n=== {s['run']} ===")
    print(f"eval file   {s['eval_file']}")
    print(f"checkpoint  {s['checkpoint']}")
    print(f"success     {s['success']}/{s['episodes']} = {s['success'] / max(s['episodes'], 1):.0%}   (95% CI {lo:.0%}-{hi:.0%})")
    dist = "  ".join(f"{i}:{s['count_dist'].get(i, 0)}" for i in range(4))
    print(f"blocks correct per episode   mean {s['mean_correct']:.2f} / 3    distribution {dist}")
    print("per block      " + "  ".join(f"{o:>10}" for o in OUTCOMES))
    for c in COLORS:
        print(f"  {c:<12} " + "  ".join(f"{s['per_color'][c].get(o, 0):>10}" for o in OUTCOMES))
    print("per bin order  " + "  ".join(f"{p}: {ok}/{tot}" for p, (ok, tot) in s["per_perm"].items()))
    if s["wrong_bin"]:
        print("wrong-bin placements:")
        for k, v in s["wrong_bin"].most_common():
            print(f"  {v} x {k}")
    for w in s["warnings"]:
        print(f"WARNING: {w}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "JSONL", "CSV"), required=True)
    ap.add_argument("--out", help="per-episode CSV to write (one row per episode, all runs)")
    args = ap.parse_args()

    all_rows = []
    summaries = []
    for label, jsonl, trace in args.run:
        s, rows = summarize(label, jsonl, trace)
        print_summary(s)
        summaries.append(s)
        all_rows.extend(rows)

    if len(summaries) > 1:
        print("\n=== side by side ===")
        print(f"{'run':<20} {'success':>10} {'95% CI':>12} {'mean correct':>13}")
        for s in summaries:
            lo, hi = s["ci"]
            print(f"{s['run']:<20} {s['success']:>4}/{s['episodes']:<5} {lo:>5.0%}-{hi:<5.0%} {s['mean_correct']:>13.2f}")

    if args.out:
        cols = ["run", "episode", "perm", "status", "n_correct", *COLORS, *(f"{c}_into" for c in COLORS)]
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nper-episode table -> {args.out}")


if __name__ == "__main__":
    main()
