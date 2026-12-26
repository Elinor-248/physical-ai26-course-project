"""colorsort_sm_v2 -> colorsort_sm_v2_binpos: same 107 episodes, plus the bin positions as a policy input.
No new recording. Run from the repo root in the general environment (.venv):  python C_analysis/make_v2_binpos.py"""
import glob, itertools, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from bin_state import BINS, CENTER, KEY, NAMES, SCALE, bin_vector

ORG, BASE, OUT = "PhysicalTIIPM", "colorsort_sm_v2", "colorsort_sm_v2_binpos"
ROOT = Path("datasets") / ORG
PERMS = list(itertools.permutations(range(4), 3))
EXPECTED = (107, 262114)
COLS = [f"object_position.{b}" for b in BINS]


def main():
    from lerobot.datasets.dataset_tools import add_features
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if (ROOT / OUT).exists():
        sys.exit(f"{ROOT / OUT} already exists. If the last run was interrupted, move that folder away and run again.")
    src = LeRobotDataset(f"{ORG}/{BASE}", root=ROOT / BASE)
    if (src.meta.total_episodes, src.meta.total_frames) != EXPECTED:
        sys.exit(f"Stop: {BASE} is incomplete: {src.meta.total_episodes} episodes, {src.meta.total_frames} frames")

    def value(row, episode, frame):
        return bin_vector([row[c] for c in COLS])

    info = {"dtype": "float32", "shape": (len(NAMES),), "names": NAMES}
    out = add_features(src, {KEY: (value, info)}, output_dir=ROOT / OUT, repo_id=f"{ORG}/{OUT}")

    files = sorted(glob.glob(str(ROOT / OUT / "data" / "*" / "*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", KEY] + COLS) for f in files], ignore_index=True)
    state = np.stack(df[KEY].to_numpy())
    back = state.reshape(-1, 3, 2) * SCALE + CENTER
    truth = np.stack([np.stack(df[c].to_numpy())[:, :2] for c in COLS], axis=1)
    error = float(np.abs(back - truth).max())
    moved = float(df.assign(**{f"s{i}": state[:, i] for i in range(6)}).groupby("episode_index")[
        [f"s{i}" for i in range(6)]].agg(np.ptp).to_numpy().max())
    first = pd.DataFrame(state).groupby(df.episode_index.to_numpy()).first().to_numpy().reshape(-1, 3, 2)[:, :, 1]
    orders = Counter(PERMS.index(tuple(int(s) for s in np.rint(y + 1.5))) for y in first)
    held_out = {i: orders[i] for i in (2, 10, 13, 23)}
    ok = ((out.meta.total_episodes, out.meta.total_frames) == EXPECTED and state.shape == (EXPECTED[1], 6)
          and np.isfinite(state).all() and error < 1e-3 and moved < 0.05 and not any(held_out.values()) and len(orders) == 20)
    print(f"{OUT}: {out.meta.total_episodes} episodes, {out.meta.total_frames} frames, input range {state.min():.2f} to {state.max():.2f}")
    print(f"max position error {error:.6f} m; max change inside an episode {moved:.4f}; {len(orders)} bin orders; held out: {held_out}")
    print("CHECK:", "PASS" if ok else "FAIL, do not train")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
