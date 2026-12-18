"""Count the bin order (permutation id) of every episode in a color sorting dataset.

The bins are recorded as object_position.<color>_bin. In the first frame of each
episode every bin is assigned to its nearest slot, which gives the (green, blue, red)
slot tuple and the permutation id used by color_sorting_env_cfg.py. The script also
prints how far bins sit from their slot centers, to confirm the v2 position jitter.

Usage:
    python A_tools/scan_bin_perms.py datasets/PhysicalTIIPM/colorsort_sm_v1
    python A_tools/scan_bin_perms.py datasets/PhysicalTIIPM/colorsort_sm_v2 --layout v2
"""

import argparse
import glob
import itertools
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

COLORS = ("green", "blue", "red")
BINS = tuple(f"{c}_bin" for c in COLORS)
# Keep in sync with LAYOUTS in color_sorting_env_cfg.py.
SLOTS = {
    "v1": ((3.00, 0.60), (3.00, 0.80), (3.00, 1.00)),
    "v2": ((3.00, 0.55), (3.00, 0.70), (3.00, 0.85), (3.00, 1.00)),
}
HELD_OUT = {
    "v1": ((2, 1, 0),),
    "v2": ((3, 2, 1), (1, 3, 0), (2, 0, 3), (0, 2, 1)),
}


def main(root: str, layout: str) -> None:
    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        sys.exit(f"No parquet under {root}/data/")
    cols = ["episode_index", "frame_index"] + [f"object_position.{b}" for b in BINS]
    df = pd.concat((pd.read_parquet(f, columns=cols) for f in files), ignore_index=True)
    first = df.sort_values("frame_index").groupby("episode_index").first()

    slots = np.asarray(SLOTS[layout])
    perms = list(itertools.permutations(range(len(slots)), 3))
    held_out = {perms.index(h) for h in HELD_OUT[layout]}

    ids, offsets = [], []
    for _, row in first.iterrows():
        slot_of = []
        for b in BINS:
            xy = np.asarray(row[f"object_position.{b}"])[:2]
            s = int(np.argmin(np.linalg.norm(slots - xy, axis=1)))
            slot_of.append(s)
            offsets.append(xy - slots[s])
        ids.append(perms.index(tuple(slot_of)) if len(set(slot_of)) == 3 else -1)

    counts = Counter(ids)
    n = len(ids)
    names = [f"y={y:.2f}" for _, y in slots]
    print(f"Layout {layout}: {n} episodes, {len(perms)} permutations")
    print("id  (green, blue, red) slots   bins near -> far          episodes  share")
    for pid, perm in enumerate(perms):
        order = ["-"] * len(slots)
        for color, slot in zip(COLORS, perm):
            order[slot] = color
        c = counts.get(pid, 0)
        tag = "  HELD OUT" if pid in held_out else ""
        print(f"{pid:2d}  {str(perm):24s}  {', '.join(order):26s}  {c:7d}  {c / n:6.1%}{tag}")
    if counts.get(-1):
        print(f"WARNING: {counts[-1]} episodes had two bins nearest the same slot.")
    leaked = sum(counts.get(h, 0) for h in held_out)
    if leaked:
        print(f"WARNING: {leaked} episodes use a held-out permutation.")
    off = np.asarray(offsets)
    print(f"bin offset from slot center: x {off[:, 0].min():+.3f}..{off[:, 0].max():+.3f} m, "
          f"y {off[:, 1].min():+.3f}..{off[:, 1].max():+.3f} m  ({', '.join(names)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--layout", choices=sorted(SLOTS), default="v1")
    a = ap.parse_args()
    main(a.root, a.layout)
