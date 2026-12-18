"""G02 Advanced Level evaluation, layout v2: all four held-out orders.

Run with ADV_LAYOUT=v2 set in the shell, because the layout is chosen when the task
module is first imported:

    ADV_LAYOUT=v2 python scripts/rollout.py --task eval_advanced/color_sorting_v2_heldout_all_eval.py --seed 42 ...

Layout v2: four bin slots (y = 0.55 / 0.70 / 0.85 / 1.00), three bins per episode,
24 bin orders, bins shifted per episode. Evaluation shifts are smaller than in training
(+/-2 cm x, +/-1 cm y vs +/-3 cm, +/-1.5 cm), like the blocks (+/-3 cm vs +/-4 cm).
Everything else matches color_sorting_eval.py.

Bin orders: the four held-out ids (task.DEFAULT_HOLDOUT), none of which appear in training.
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.color_sorting import color_sorting_env_cfg as task

if task.ADV_LAYOUT != "v2":
    raise RuntimeError("Set ADV_LAYOUT=v2 before running this evaluation file.")

configure_seed(42)

EVAL_PERMS = tuple(task.DEFAULT_HOLDOUT)


@configclass
class ColorSortingV2HeldOutAllEvalEnvCfg(task.ColorSortingEnvCfg):
    bin_perms: tuple[int, ...] = EVAL_PERMS
    block_jitter: float = 0.03
    bin_jitter: tuple[float, float] = (0.02, 0.01)


TASK_ID = "G02-ColorSorting-V2-HeldOutAll-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ColorSortingV2HeldOutAllEvalEnvCfg"},
)
