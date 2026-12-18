"""Count the bin order (permutation id) of every episode in a color sorting dataset.

The bins are recorded as object_position.<color>_bin. In the first frame of each
episode the three bins sit in three slots along y; ranking their y values gives the
slot of each color, which is the permutation used by color_sorting_env_cfg.py.

Usage:
    python A_tools/scan_bin_perms.py datasets/PhysicalTIIPM/colorsort_sm_v1
"""

import glob
import itertools
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

BINS = ("green_bin", "blue_bin", "red_bin")
PERMUTATIONS = list(itertools.permutations(range(3)))
SLOT_ORDER = {0: "y=0.60", 1: "y=0.80", 2: "y=1.00"}


def main(root: str) -> None:
    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        sys.exit(f"No parquet under {root}/data/")
    cols = ["episode_index", "frame_index"] + [f"object_position.{b}" for b in BINS]
    df = pd.concat((pd.read_parquet(f, columns=cols) for f in files), ignore_index=True)
    first = df.sort_values("frame_index").groupby("episode_index").first()

    perms = []
    for _, row in first.iterrows():
        ys = [np.asarray(row[f"object_position.{b}"])[1] for b in BINS]
        rank = tuple(int(r) for r in np.argsort(np.argsort(ys)))
        perms.append(PERMUTATIONS.index(rank))

    counts = Counter(perms)
    n = len(perms)
    print(f"Episodes: {n}")
    print("id  slot of (green, blue, red)  order from y=0.60 to 1.00   episodes   share")
    for pid, perm in enumerate(PERMUTATIONS):
        order = [None] * 3
        for color, slot in zip(("green", "blue", "red"), perm):
            order[slot] = color
        c = counts.get(pid, 0)
        print(f"{pid:2d}  {str(perm):26s}  {', '.join(order):28s}  {c:8d}   {c / n:6.1%}")
    if counts.get(5, 0):
        print("WARNING: held-out permutation 5 appears in this dataset.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
