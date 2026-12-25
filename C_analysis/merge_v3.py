"""方案 B：colorsort_sm_v2（107 回合）＋ 新錄的 id 2 → colorsort_sm_v3。在 repo 根目錄、一般環境（.venv）執行：python C_analysis/merge_v3.py。
做法同 C_analysis/merge_v2.py，另外檢查箱子排列：新資料必須全是 id 2，且 10、13、23 仍為 0 回合。不會刪除任何資料夾。"""
import glob, itertools, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ORG, BASE, NEW, OUT = "PhysicalTIIPM", "colorsort_sm_v2", "colorsort_sm_v3_id2", "colorsort_sm_v3"
ROOT, Y = Path("datasets") / ORG, np.array([0.63, 0.76, 0.89, 1.02])
PERMS = list(itertools.permutations(range(4), 3))


def orders(root):
    cols = ["episode_index", "frame_index"] + [f"object_position.{c}_bin" for c in ("green", "blue", "red")]
    files = sorted(glob.glob(str(root / "data" / "*" / "*.parquet")))
    df = pd.concat((pd.read_parquet(f, columns=cols) for f in files), ignore_index=True)
    first = df.sort_values("frame_index").groupby("episode_index").first()
    return Counter(PERMS.index(tuple(int(np.abs(Y - r[c][1]).argmin()) for c in cols[2:])) for _, r in first.iterrows())


def main():
    from lerobot.datasets.dataset_tools import merge_datasets
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if (ROOT / OUT).exists(): sys.exit(f"{ROOT / OUT} 已存在，停止。請先告訴我，不要自行刪除。")
    parts = [LeRobotDataset(f"{ORG}/{n}", root=ROOT / n) for n in (BASE, NEW)]
    for n, d in zip((BASE, NEW), parts): print(f"{n}: {d.meta.total_episodes} 回合, {d.meta.total_frames} 幀")
    new = orders(ROOT / NEW); print("新資料的排列：", dict(new))
    if set(new) != {2}: sys.exit("停止：新資料不是全部 id 2")
    if (parts[0].meta.total_episodes, parts[0].meta.total_frames) != (107, 262114): sys.exit("停止：v2 資料不完整")
    m = merge_datasets(parts, output_repo_id=f"{ORG}/{OUT}", output_dir=ROOT / OUT)
    got = orders(ROOT / OUT); leak = {i: got[i] for i in (10, 13, 23) if got[i]}
    ok = m.meta.total_episodes == sum(p.meta.total_episodes for p in parts) and m.meta.total_frames == sum(p.meta.total_frames for p in parts) and not leak
    print(f"{OUT}: {m.meta.total_episodes} 回合, {m.meta.total_frames} 幀；id 2 有 {got[2]} 回合；保留排列外洩：{leak or '無'}")
    print("檢查結果：", "PASS" if ok else "FAIL，先不要訓練")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
