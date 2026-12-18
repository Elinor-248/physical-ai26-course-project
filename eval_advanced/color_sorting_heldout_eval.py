"""G02 Advanced Level evaluation: color sorting with the held-out bin order.

Identical to color_sorting_eval.py except for the bin order: every episode uses
permutation id 5 (red, blue, green bins from y = 0.60 to y = 1.00), which never
appears in colorsort_sm_v1. The gap between this file and color_sorting_eval.py
measures whether the policy finds bins by color or memorizes their positions.

Usage:
    python scripts/rollout.py --task eval_advanced/color_sorting_heldout_eval.py --seed 42 ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.color_sorting.color_sorting_env_cfg import ColorSortingEnvCfg

configure_seed(42)


@configclass
class ColorSortingHeldOutEvalEnvCfg(ColorSortingEnvCfg):
    bin_perms: tuple[int, ...] = (5,)
    block_jitter: float = 0.03


TASK_ID = "G02-ColorSorting-HeldOut-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ColorSortingHeldOutEvalEnvCfg"},
)
