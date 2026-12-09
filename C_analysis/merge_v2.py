"""Stage 0: merge V1 + V2 into one LeRobot dataset for training (LeRobot 0.4.4 trains on one dataset only).

Run on the GlowsAI instance, from the repo root, in the general environment (source .venv/bin/activate).
Both inputs must already be downloaded in full (data/, meta/, videos/) at their pinned revisions:
    datasets/PhysicalTIIPM/toyblocks_sm_v1   (revision 336d34d...)
    datasets/PhysicalTIIPM/toyblocks_sm_v2   (revision 1ff873f...)

    python C_analysis/merge_v2.py          # merge locally and check the counts
    python C_analysis/merge_v2.py --push   # same, then upload to the Hub and print the revision

Why a script instead of `lerobot-edit-dataset --operation.type merge`: that command loads each input with
LeRobotDataset(repo_id, root=--root), so one --root cannot point at two local datasets, and without --root it
downloads whatever the Hub's default revision is. Here every input is loaded from its own local folder, so the
merge uses exactly the pinned revisions. The merge itself is the same library function (merge_datasets).
"""
import argparse
import shutil
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

HF_ORG = "PhysicalTIIPM"
INPUTS = ["toyblocks_sm_v1", "toyblocks_sm_v2"]
OUTPUT = "toyblocks_sm_v2_combined"
EXPECTED_EPISODES = 25 + 58
EXPECTED_FRAMES = 60_625 + 143_396


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-dir", type=Path, default=Path("datasets") / HF_ORG)
    ap.add_argument("--push", action="store_true", help="Upload the merged dataset to the Hub after the checks pass.")
    ap.add_argument("--overwrite", action="store_true", help="Delete an existing merged folder first.")
    args = ap.parse_args()

    out_dir = args.datasets_dir / OUTPUT
    if out_dir.exists():
        if not args.overwrite:
            print(f"{out_dir} already exists. Re-run with --overwrite to rebuild it, or skip to the checks.")
            return 1
        shutil.rmtree(out_dir)

    datasets = []
    for name in INPUTS:
        root = args.datasets_dir / name
        if not (root / "meta" / "info.json").exists() or not (root / "videos").exists():
            print(f"missing {root}/meta or {root}/videos: download the full dataset first (see Train_runbook.md)")
            return 1
        ds = LeRobotDataset(f"{HF_ORG}/{name}", root=root)
        print(f"input  {name}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames")
        datasets.append(ds)

    merged = merge_datasets(datasets, output_repo_id=f"{HF_ORG}/{OUTPUT}", output_dir=out_dir)
    eps, frames = merged.meta.total_episodes, merged.meta.total_frames
    print(f"output {OUTPUT}: {eps} episodes, {frames} frames -> {out_dir}")

    ok = eps == EXPECTED_EPISODES and frames == EXPECTED_FRAMES
    print(f"CHECK episodes {eps} == {EXPECTED_EPISODES} and frames {frames} == {EXPECTED_FRAMES}: {'PASS' if ok else 'FAIL'}")
    if not ok:
        return 1

    if args.push:
        from huggingface_hub import HfApi
        LeRobotDataset(f"{HF_ORG}/{OUTPUT}", root=out_dir).push_to_hub()
        sha = HfApi().dataset_info(f"{HF_ORG}/{OUTPUT}").sha
        print(f"pushed {HF_ORG}/{OUTPUT}  revision {sha}   <- write this down")
    return 0


if __name__ == "__main__":
    sys.exit(main())
