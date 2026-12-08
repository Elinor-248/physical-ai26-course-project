"""Quick diversity scan of LeRobot datasets recorded with --use_lerobot_recorder.

Usage (general or simulator shell, from the repo root):
    python scan_diversity.py datasets/PhysicalTIIPM/toyblocks_sm_v2
    python scan_diversity.py datasets/PhysicalTIIPM/toyblocks_sm_v1 datasets/PhysicalTIIPM/toyblocks_sm_v2

Reads only data/*.parquet and meta/tasks.parquet (no videos). Run it after
collection has stopped; files still being written cannot be read.
This is a summary for a first look, not a replacement for scripts/store.py verify.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

BLOCKS = ["green_block", "blue_block", "red_block"]
# Public eval centers (eval/toy_blocks_collection_eval.py), +/-3 cm jitter.
EVAL_CENTER = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
EVAL_HALF = 0.03
# The three eval positions, named by the block that sits there in the eval layout.
POSITIONS = {"P_green(3.45,0.82)": (3.45, 0.82), "P_blue(3.33,0.82)": (3.33, 0.82), "P_red(3.39,0.72)": (3.39, 0.72)}
INTENSITY = (2500.0, 8000.0)
TEMPERATURE = (3000.0, 6500.0)
FPS = 60


def load(root):
    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        sys.exit(f"No parquet under {root}/data/")
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    df["source"] = os.path.basename(root.rstrip("/"))
    tasks_path = os.path.join(root, "meta", "tasks.parquet")
    tasks = pd.read_parquet(tasks_path) if os.path.exists(tasks_path) else None
    return df, tasks


def task_form(text):
    return "color" if "object" in str(text) else "name"


def main(roots):
    frames, task_tables = [], []
    for r in roots:
        df, tasks = load(r)
        frames.append(df)
        task_tables.append((df["source"].iloc[0], tasks))
    df = pd.concat(frames, ignore_index=True)
    key = ["source", "episode_index"]
    first = df.sort_values("frame_index").groupby(key, sort=False).first().reset_index()
    length = df.groupby(key).size().rename("frames").reset_index()
    first = first.merge(length, on=key)
    n = len(first)

    print(f"== Datasets: {', '.join(roots)}")
    print(f"Episodes: {n}   ({first.groupby('source').size().to_dict()})")

    sec = first["frames"] / FPS
    print("\n== 1. Episode length (timing diversity)")
    print(f"frames min/median/max: {first['frames'].min()} / {int(first['frames'].median())} / {first['frames'].max()}")
    print(f"seconds min/median/max: {sec.min():.1f} / {sec.median():.1f} / {sec.max():.1f}")
    print(f"distinct lengths: {first['frames'].nunique()} of {n} episodes")

    xy = {b: np.stack(first[f"object_position.{b}"].values)[:, :2] for b in BLOCKS}

    print("\n== 2. Initial positions (m)")
    for b in BLOCKS:
        p = xy[b]
        print(f"{b:12s} x {p[:,0].min():.3f}-{p[:,0].max():.3f}   y {p[:,1].min():.3f}-{p[:,1].max():.3f}")

    print("\n== 3. Color x eval position (episodes whose block is within 6 cm of that position)")
    print("   Each position should hold more than one color if the color-position binding is broken.")
    header = "            " + "  ".join(f"{k:>18s}" for k in POSITIONS) + "   other"
    print(header)
    for b in BLOCKS:
        counts = []
        assigned = np.zeros(n, dtype=bool)
        for c in POSITIONS.values():
            near = np.linalg.norm(xy[b] - np.array(c), axis=1) <= 0.06
            counts.append(int(near.sum()))
            assigned |= near
        print(f"{b:12s}" + "  ".join(f"{v:>18d}" for v in counts) + f"   {int((~assigned).sum()):5d}")

    print("\n== 4. Coverage of each color's own eval region (+/-3 cm, 2x2 grid, cells needing >= 2)")
    for b in BLOCKS:
        cx, cy = EVAL_CENTER[b]
        p = xy[b]
        inside = (np.abs(p[:, 0] - cx) <= EVAL_HALF) & (np.abs(p[:, 1] - cy) <= EVAL_HALF)
        q = p[inside]
        grid = np.zeros((2, 2), dtype=int)
        for x, y in q:
            i = min(int((x - (cx - EVAL_HALF)) / EVAL_HALF), 1)
            j = min(int((y - (cy - EVAL_HALF)) / EVAL_HALF), 1)
            grid[i, j] += 1
        met = int((grid >= 2).sum())
        print(f"{b:12s} in region: {int(inside.sum()):3d}   cells x-/y- {grid[0,0]} x-/y+ {grid[0,1]} x+/y- {grid[1,0]} x+/y+ {grid[1,1]}   cells met {met}/4")

    print("\n== 5. Lighting (eval range 2500-8000, 3000-6500 K; 3x3 grid, cells needing >= 2)")
    light = np.stack(first["lighting.rect_light"].values)
    inten, temp = light[:, 0], light[:, 1]
    print(f"intensity {inten.min():.0f}-{inten.max():.0f}   temperature {temp.min():.0f}-{temp.max():.0f} K")
    ie = np.linspace(*INTENSITY, 4)
    te = np.linspace(*TEMPERATURE, 4)
    grid, _, _ = np.histogram2d(inten, temp, bins=[ie, te])
    grid = grid.astype(int)
    print("rows = intensity low/mid/high, cols = temperature warm/mid/cool")
    for row in grid:
        print("   " + "  ".join(f"{v:3d}" for v in row))
    print(f"cells met: {int((grid >= 2).sum())}/9")

    print("\n== 6. Task text form")
    for src, tasks in task_tables:
        sub = first[first["source"] == src]
        if tasks is None or "task_index" not in sub:
            print(f"{src}: tasks.parquet not found")
            continue
        t = tasks.reset_index()
        text_col = "task" if "task" in t.columns else t.columns[0]
        idx_to_text = dict(zip(t["task_index"], t[text_col])) if "task_index" in t.columns else {}
        forms = sub["task_index"].map(lambda i: task_form(idx_to_text.get(int(i), ""))).value_counts().to_dict()
        print(f"{src}: {forms}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
