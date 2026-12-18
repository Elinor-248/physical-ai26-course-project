"""G02 Advanced Level evaluation: color sorting with the bin orders seen in training.

Same scene, robot, cameras and success check as HCIS-ColorSorting-SingleArm-v0.
Evaluation settings follow eval/toy_blocks_collection_eval.py:
- blocks at the evaluation positions with +/-3 cm jitter (training used +/-4 cm)
- lighting 2500-8000, 3000-6500 K
- name and color references, 50/50
- 60 s episodes

Bin orders: permutation ids 0-4, the five orders in colorsort_sm_v1.
Use color_sorting_heldout_eval.py for the order that never appears in training.

Usage:
    python scripts/rollout.py --task eval_advanced/color_sorting_eval.py --seed 42 ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.color_sorting.color_sorting_env_cfg import ColorSortingEnvCfg

configure_seed(42)


@configclass
class ColorSortingEvalEnvCfg(ColorSortingEnvCfg):
    bin_perms: tuple[int, ...] = (0, 1, 2, 3, 4)
    block_jitter: float = 0.03


TASK_ID = "G02-ColorSorting-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ColorSortingEvalEnvCfg"},
)
