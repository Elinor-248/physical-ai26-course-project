"""Load an evaluation file, reset it a few times and print the bin order and block positions.

No policy is needed. This only checks that the file registers a task, the scene builds,
and the bin order and block jitter follow the file's settings.

Usage (simulator environment):
    python A_tools/check_eval_cfg.py eval_advanced/color_sorting_eval.py
    python A_tools/check_eval_cfg.py eval_advanced/color_sorting_heldout_eval.py
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("eval_file")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--resets", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
simulation_app = AppLauncher(vars(args)).app

import gymnasium as gym  # noqa: E402
import simulator.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from simulator.tasks.external import resolve_task  # noqa: E402

BLOCKS = ("green_block", "blue_block", "red_block")


def main() -> None:
    task_id = resolve_task(args.eval_file)
    cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.use_joint_position_actions()
    env = gym.make(task_id, cfg=cfg).unwrapped
    print(f"[CHECK] task id: {task_id}", flush=True)
    print(f"[CHECK] bin_perms: {tuple(cfg.bin_perms)}  block_jitter: {cfg.block_jitter}", flush=True)
    print(f"[CHECK] termination terms: {env.termination_manager.active_terms}", flush=True)
    seen = set()
    max_offset = 0.0
    centers = {b: getattr(cfg.scene, b).init_state.pos[:2] for b in BLOCKS}
    for i in range(args.resets):
        env.reset()
        perms = list(env.bin_permutation)
        seen.update(perms)
        for b in BLOCKS:
            local = (env.scene[b].data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]).cpu()
            for row in local.tolist():
                max_offset = max(max_offset, abs(row[0] - centers[b][0]), abs(row[1] - centers[b][1]))
        print(f"[CHECK] reset {i}: bin permutation per env {perms}", flush=True)
    print(f"[CHECK] permutations seen: {sorted(seen)}", flush=True)
    print(f"[CHECK] largest block offset from its center: {max_offset:.3f} m", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
