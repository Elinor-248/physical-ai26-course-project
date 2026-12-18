"""放置點比對：heldout 回合的動作最像哪一種訓練排列的示範？

對訓練資料（colorsort_sm_v1）的每個示範回合，和 rollout 軌跡 CSV 的每個評估回合，用同一個定義計算：
- 夾取順序：三個積木第一次被抬起（z 比 0.5 秒時高 5 cm 以上）的先後。
- 放置點：積木最後一幀仍被抬著時的 (x, y)，也就是鬆開前懸在箱子上方的位置。

再把每個評估回合的放置點，跟各排列示範的平均放置點比距離：
- 候選 0-4：訓練排列，用示範的平均放置點。
- 候選 5（held-out 的正確答案）：沒有示範，用「排列 5 的箱子位置 + 示範裡積木相對箱子的平均偏移」推算。
距離 = 有被抬起的積木，放置點到候選放置點的距離平均（公分）。

    python C_analysis/adv_placement_match.py \
        --dataset datasets/PhysicalTIIPM/colorsort_sm_v1/data/chunk-000/file-000.parquet \
        --run 68k-heldout <jsonl> <csv> --run 102k-heldout <jsonl> <csv> --run 68k-seen <jsonl> <csv> \
        --out-dir C_analysis/results/ADV1
需要 pandas、pyarrow（讀 parquet），畫圖需要 matplotlib。
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from collections import Counter, defaultdict

COLORS = ("green", "blue", "red")
PERMUTATIONS = list(itertools.permutations(range(3)))  # id -> (green slot, blue slot, red slot)
SLOT_Y = (0.60, 0.80, 1.00)
BIN_X = 3.00
LIFT_M, SETTLE_S = 0.05, 0.5


def perm_from_bins(bin_y: dict[str, float]) -> int:
    order = sorted(COLORS, key=lambda c: bin_y[c])
    return PERMUTATIONS.index(tuple(order.index(c) for c in COLORS))


def events(times, pos_by_color):
    """pos_by_color[c] = list of (x, y, z) aligned with times -> (pick order, placement xy per color)."""
    i0 = next((i for i, t in enumerate(times) if t >= SETTLE_S), 0)
    first_lift, place = {}, {}
    for c in COLORS:
        z0 = pos_by_color[c][i0][2]
        lifted = [i for i, p in enumerate(pos_by_color[c]) if p[2] - z0 >= LIFT_M]
        if lifted:
            first_lift[c] = lifted[0]
            x, y, _ = pos_by_color[c][lifted[-1]]
            place[c] = (x, y)
    order = tuple(sorted(first_lift, key=first_lift.get))
    return order, place


def load_demos(parquet: str) -> list[dict]:
    import pandas as pd

    cols = ["episode_index", "timestamp"] + [f"object_position.{c}_{k}" for c in COLORS for k in ("block", "bin")]
    df = pd.read_parquet(parquet, columns=cols)
    out = []
    for ep, g in df.groupby("episode_index", sort=True):
        g = g.sort_values("timestamp")
        first = g.iloc[0]
        bins = {c: list(first[f"object_position.{c}_bin"]) for c in COLORS}
        pos = {c: [list(v) for v in g[f"object_position.{c}_block"]] for c in COLORS}
        order, place = events(list(g["timestamp"]), pos)
        out.append({"episode": int(ep), "perm": perm_from_bins({c: bins[c][1] for c in COLORS}), "bins": bins, "order": order, "place": place})
    return out


def load_rollout(jsonl: str, trace: str) -> list[dict]:
    starts = {}
    with open(jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "episode" and r["status"] != "aborted":
                starts[r["episode"]] = r
    rows = defaultdict(list)
    with open(trace, newline="") as f:
        for r in csv.DictReader(f):
            rows[int(r["episode"])].append(r)
    out = []
    for ep, rec in sorted(starts.items()):
        if ep not in rows:
            continue
        rr = rows[ep]
        objs = rec["factors"]["object_position"]
        bins = {c: objs[f"{c}_bin"] for c in COLORS}
        pos = {c: [(float(r[f"{c}_x"]), float(r[f"{c}_y"]), float(r[f"{c}_z"])) for r in rr] for c in COLORS}
        order, place = events([float(r["time_s"]) for r in rr], pos)
        out.append({"episode": ep, "status": rec["status"], "perm": perm_from_bins({c: bins[c][1] for c in COLORS}), "order": order, "place": place})
    return out


def mean_xy(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def build_templates(demos: list[dict]) -> tuple[dict, dict, dict]:
    """Mean placement per (perm, color); mean offset of placement from its own bin per color; pick orders per perm."""
    by = defaultdict(list)
    offsets = defaultdict(list)
    orders = defaultdict(Counter)
    for d in demos:
        orders[d["perm"]][d["order"]] += 1
        for c, (x, y) in d["place"].items():
            by[(d["perm"], c)].append((x, y))
            bx, by_ = d["bins"][c][0], d["bins"][c][1]
            offsets[c].append((x - bx, y - by_))
    templates = {k: mean_xy(v) for k, v in by.items()}
    off = {c: mean_xy(v) for c, v in offsets.items()}
    # Held-out order 5: no demos; expected placement = its bin slot + mean offset.
    for p in range(len(PERMUTATIONS)):
        if any((p, c) not in templates for c in COLORS):
            for i, c in enumerate(COLORS):
                templates[(p, c)] = (BIN_X + off[c][0], SLOT_Y[PERMUTATIONS[p][i]] + off[c][1])
    return templates, off, orders


def nearest(place: dict, templates: dict, candidates) -> list[tuple[float, int]]:
    scored = []
    for p in candidates:
        ds = [math.dist(place[c], templates[(p, c)]) for c in place]
        if ds:
            scored.append((100 * sum(ds) / len(ds), p))
    return sorted(scored)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--run", nargs=3, action="append", metavar=("LABEL", "JSONL", "CSV"), required=True)
    ap.add_argument("--out-dir")
    args = ap.parse_args()

    demos = load_demos(args.dataset)
    templates, off, orders = build_templates(demos)
    cands = range(len(PERMUTATIONS))
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    say(f"training demos: {len(demos)} episodes")
    say("mean placement per order (x, y in m); order 5 = bin slot + mean demo offset (no demos)")
    for p in cands:
        n = sum(d["perm"] == p for d in demos)
        cells = "  ".join(f"{c} ({templates[(p, c)][0]:.3f}, {templates[(p, c)][1]:.3f})" for c in COLORS)
        say(f"  order {p} [{n:>2} demos]  {cells}")
    say("pick order in demos (first lifted first): " + "; ".join(
        f"order {p}: " + ", ".join(f"{'>'.join(o)} x{k}" for o, k in orders[p].most_common()) for p in sorted(orders)))

    # Sanity check: each demo's own placements should be nearest to its own order.
    hit = sum(nearest(d["place"], templates, cands)[0][1] == d["perm"] for d in demos if d["place"])
    say(f"check on demos: nearest order == own order for {hit}/{len(demos)}")

    per_episode = []
    for label, jsonl, trace in args.run:
        eps = load_rollout(jsonl, trace)
        say(f"\n=== {label} ({len(eps)} episodes) ===")
        near = Counter()
        same_as_own = 0
        d_own, d_4 = [], []
        for e in eps:
            sc = nearest(e["place"], templates, cands)
            if not sc:
                continue
            best_d, best_p = sc[0]
            near[best_p] += 1
            same_as_own += best_p == e["perm"]
            dist = dict((p, d) for d, p in sc)
            d_own.append(dist[e["perm"]])
            d_4.append(dist[4])
            per_episode.append({"run": label, "episode": e["episode"], "true_order": e["perm"], "status": e["status"],
                                "pick_order": ">".join(e["order"]), "nearest_order": best_p,
                                "dist_nearest_cm": round(best_d, 2), "dist_true_order_cm": round(dist[e["perm"]], 2),
                                "dist_order4_cm": round(dist[4], 2),
                                "second_order": sc[1][1] if len(sc) > 1 else "", "dist_second_cm": round(sc[1][0], 2) if len(sc) > 1 else ""})
        n = sum(near.values())
        say("nearest order: " + ", ".join(f"{p}: {k}/{n}" for p, k in sorted(near.items())))
        say(f"nearest == the episode's real order: {same_as_own}/{n}")
        if d_own:
            say(f"mean distance to the real order's placements: {sum(d_own) / len(d_own):.1f} cm; to order 4's: {sum(d_4) / len(d_4):.1f} cm")
        say("pick order: " + ", ".join(f"{'>'.join(o)} x{k}" for o, k in Counter(e["order"] for e in eps).most_common()))

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "placement_match.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
        with open(os.path.join(args.out_dir, "placement_match_per_episode.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_episode[0]))
            w.writeheader()
            w.writerows(per_episode)
        plot(demos, args.run, templates, os.path.join(args.out_dir, "placement_match.png"))
        print(f"\nwrote placement_match.txt, placement_match_per_episode.csv, placement_match.png to {args.out_dir}")


def plot(demos, runs, templates, path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    col = {"green": "#2e8b57", "blue": "#2f5fb3", "red": "#c0392b"}
    held = [r for r in runs if "heldout" in r[0]]
    fig, axes = plt.subplots(1, 1 + len(held), figsize=(4.2 * (1 + len(held)), 4.6), sharey=True)
    axes = list(axes) if hasattr(axes, "__len__") else [axes]

    def bins(ax, p, title):
        for i, c in enumerate(COLORS):
            y = SLOT_Y[PERMUTATIONS[p][i]]
            ax.add_patch(Rectangle((y - 0.047, BIN_X - 0.066), 0.094, 0.132, fill=False, ec=col[c], lw=2))
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, 1.1)
        ax.set_ylim(2.88, 3.12)
        ax.set_xlabel("y (m)   robot side ->  far side")
        ax.grid(alpha=0.2)

    ax = axes[0]
    bins(ax, 4, "Training demos, order 4\n(blue, red, green)")
    for d in demos:
        if d["perm"] == 4:
            for c, (x, y) in d["place"].items():
                ax.plot(y, x, "o", ms=4, color=col[c], alpha=0.6)
    ax.set_ylabel("x (m)")
    for ax, (label, jsonl, trace) in zip(axes[1:], held):
        bins(ax, 5, f"{label}\nbins: order 5 (red, blue, green)")
        for e in load_rollout(jsonl, trace):
            for c, (x, y) in e["place"].items():
                ax.plot(y, x, "o", ms=4, color=col[c], alpha=0.6)
    fig.suptitle("Placement points (top view). Dot colour = block colour; box outline = bin colour", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
