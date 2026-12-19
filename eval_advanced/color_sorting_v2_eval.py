"""G02 Advanced Level evaluation, layout v2: bin orders seen in training.

Run with ADV_LAYOUT=v2 set in the shell, because the layout is chosen when the task
module is first imported:

    ADV_LAYOUT=v2 python scripts/rollout.py --task eval_advanced/color_sorting_v2_eval.py --seed 42 ...

Layout v2: four bin slots (y = 0.63 / 0.76 / 0.89 / 1.02), three bins per episode,
24 bin orders, bins shifted per episode. Evaluation shifts are smaller than in training
(+/-2 cm x, +/-1 cm y vs +/-3 cm, +/-1.5 cm), like the blocks (+/-3 cm vs +/-4 cm).
Everything else matches color_sorting_eval.py.

Bin orders: the 20 training ids (every id not held out).
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.color_sorting import color_sorting_env_cfg as task

if task.ADV_LAYOUT != "v2":
    raise RuntimeError("Set ADV_LAYOUT=v2 before running this evaluation file.")

configure_seed(42)

EVAL_PERMS = tuple(i for i in range(len(task.PERMUTATIONS)) if i not in task.DEFAULT_HOLDOUT)


@configclass
class ColorSortingV2EvalEnvCfg(task.ColorSortingEnvCfg):
    bin_perms: tuple[int, ...] = EVAL_PERMS
    block_jitter: float = 0.03
    bin_jitter: tuple[float, float] = (0.02, 0.01)


TASK_ID = "G02-ColorSorting-V2-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:ColorSortingV2EvalEnvCfg"},
)
