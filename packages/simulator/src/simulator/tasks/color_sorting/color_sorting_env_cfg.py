"""Color-matched block sorting (Advanced Level, group G02).

The robot places the green, blue and red blocks into the bin of the same color.
The bins sit in fixed slots, and their order is drawn again at every reset,
so the drop target can only be found by color.

Bin order
---------
Layout v1 (default, colorsort_sm_v1): three slots at x = 3.00, y = 0.60 / 0.80 / 1.00,
6 permutations, id 5 (red, blue, green) held out.
Layout v2 (ADV_LAYOUT=v2): four slots at y = 0.63 / 0.76 / 0.89 / 1.02, bins turned so the
short side runs along y, and each bin shifted by up to +/-3 cm (x) and +/-1 cm (y) per
episode. Three of the four slots hold a bin, giving 24 permutations; four are held out.
A permutation (g, b, r) gives the slot of the green, blue and red bin. The order is
recorded through the bins' start positions (``object_position.<color>_bin``).

Environment variables (read at import time):
    ADV_LAYOUT   "v1" (default) or "v2".
    ADV_PERMS    comma-separated permutation ids to draw from, e.g. "0,1,2,3,4".
                 Default: every id not in ADV_HOLDOUT (the training set).
    ADV_HOLDOUT  comma-separated ids kept out of training.
                 Default: v1 "5"; v2 the four ids printed at import.
"""

import itertools
import math
import os
import random

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"
TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)

COLORS = ("green", "blue", "red")
BLOCK_NAMES = tuple(f"{c}_block" for c in COLORS)
BIN_NAMES = tuple(f"{c}_bin" for c in COLORS)
RGB = {"green": (0.10, 0.65, 0.20), "blue": (0.10, 0.30, 0.85), "red": (0.85, 0.12, 0.10)}

# ---------------------------------------------------------------------------
# Bins: the Entry Level storage box, scaled down and recolored.
# Full-size footprint relative to the root (measured for the Entry Level task):
# x -0.1525..0.1432, y -0.1059..0.1032, height 0.109 m. The root is the bottom.
# ---------------------------------------------------------------------------
BIN_SCALE = 0.5
BIN_Z = 0.36348
_SHRINK = 0.01
BIN_X_RANGE = (-0.1525 * BIN_SCALE + _SHRINK, 0.1432 * BIN_SCALE - _SHRINK)
BIN_Y_RANGE = (-0.1059 * BIN_SCALE + _SHRINK, 0.1032 * BIN_SCALE - _SHRINK)
BIN_Z_RANGE = (0.0, 0.10)

# Layouts, selected with ADV_LAYOUT at import time.
#   v1: three slots, long side of each bin along world y (colorsort_sm_v1). Unchanged.
#   v2: four slots, bins turned 90 degrees so the short side (~10.4 cm) runs along y,
#       plus a per-episode position jitter. Three of the four slots are used each episode,
#       which gives 24 bin orders and breaks the "one cue -> one memorized layout" shortcut.
# held_out lists (green slot, blue slot, red slot) tuples kept out of training.
LAYOUTS = {
    "v1": {
        "rot": (0.707, 0.0, 0.0, 0.707),
        "slots": ((3.00, 0.60), (3.00, 0.80), (3.00, 1.00)),
        "jitter": (0.0, 0.0),
        "held_out": ((2, 1, 0),),
    },
    "v2": {
        "rot": (1.0, 0.0, 0.0, 0.0),
        "slots": ((3.00, 0.63), (3.00, 0.76), (3.00, 0.89), (3.00, 1.02)),
        "jitter": (0.03, 0.01),
        # (3, 2, 1) = red 0.70, blue 0.85, green 1.00: the v1 held-out order on the far three
        # slots. Its sibling (3, 1, 2), with red and blue swapped, stays in training.
        "held_out": ((3, 2, 1), (1, 3, 0), (2, 0, 3), (0, 2, 1)),
    },
}
ADV_LAYOUT = os.environ.get("ADV_LAYOUT", "v1").strip().lower()
if ADV_LAYOUT not in LAYOUTS:
    raise ValueError(f"ADV_LAYOUT must be one of {sorted(LAYOUTS)}, got {ADV_LAYOUT!r}")
_LAYOUT = LAYOUTS[ADV_LAYOUT]
BIN_ROT = _LAYOUT["rot"]
BIN_SLOTS = _LAYOUT["slots"]
BIN_JITTER: tuple[float, float] = _LAYOUT["jitter"]  # max |dx|, |dy| (m) added to the slot

# Permutation id -> (green slot, blue slot, red slot), itertools order.
# v1: 6 ids (unchanged numbering, held-out id 5). v2: 24 ids.
PERMUTATIONS: tuple[tuple[int, int, int], ...] = tuple(itertools.permutations(range(len(BIN_SLOTS)), 3))
DEFAULT_HOLDOUT = tuple(PERMUTATIONS.index(p) for p in _LAYOUT["held_out"])


def _ids_from_env(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(name, "").strip()
    return tuple(int(p) for p in raw.split(",") if p.strip()) if raw else default


ADV_HOLDOUT: tuple[int, ...] = _ids_from_env("ADV_HOLDOUT", DEFAULT_HOLDOUT)
ADV_PERMS: tuple[int, ...] = _ids_from_env(
    "ADV_PERMS", tuple(i for i in range(len(PERMUTATIONS)) if i not in ADV_HOLDOUT)
)
if not ADV_PERMS or any(p not in range(len(PERMUTATIONS)) for p in ADV_PERMS + ADV_HOLDOUT):
    raise ValueError(f"ADV_PERMS/ADV_HOLDOUT must list ids in 0..{len(PERMUTATIONS) - 1}")
if ADV_HOLDOUT != DEFAULT_HOLDOUT:
    print(f"[ADV] WARNING: ADV_HOLDOUT={ADV_HOLDOUT} differs from the {ADV_LAYOUT} default {DEFAULT_HOLDOUT}")
print(
    f"[ADV] layout={ADV_LAYOUT} permutations={ADV_PERMS} holdout={ADV_HOLDOUT} "
    f"bin_jitter={BIN_JITTER} table={[PERMUTATIONS[p] for p in ADV_PERMS]}"
)

# Blocks: the public eval layout of the Entry Level task, +/-4 cm.
BLOCK_XY = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
BLOCK_ROT = {
    "green_block": (0.707, 0.0, 0.0, 0.707),
    "blue_block": (0.707, 0.0, 0.0, 0.707),
    "red_block": (0.26788, -0.2733, 0.65215, 0.65441),
}
BLOCK_USD = {
    "green_block": LIVING_OBJECTS_ROOT / "Bridge" / "Bridge.usd",
    "blue_block": LIVING_OBJECTS_ROOT / "Cylinder" / "Cylinder.usd",
    "red_block": LIVING_OBJECTS_ROOT / "Triangle" / "Triangle.usd",
}
BLOCK_JITTER = 0.04


def _block_cfg(name: str) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{name}",
        spawn=sim_utils.UsdFileCfg(usd_path=str(BLOCK_USD[name]), mass_props=MassPropertiesCfg(mass=0.1)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BLOCK_XY[name], 0.45), rot=BLOCK_ROT[name]),
    )


def _bin_cfg(color: str, slot: int) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Scene/{color}_bin",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Storage_Box" / "storage_box.usd"),
            scale=(0.01 * BIN_SCALE,) * 3,  # the USD already carries scale 0.01
            mass_props=MassPropertiesCfg(mass=0.3),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=RGB[color], roughness=0.6),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BIN_SLOTS[slot], BIN_Z), rot=BIN_ROT),
    )


@configclass
class ColorSortingSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Living room table with three blocks and three colored bins."""

    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    green_block: RigidObjectCfg = _block_cfg("green_block")
    blue_block: RigidObjectCfg = _block_cfg("blue_block")
    red_block: RigidObjectCfg = _block_cfg("red_block")

    # Default slots = permutation 0; the reset event moves them.
    green_bin: RigidObjectCfg = _bin_cfg("green", PERMUTATIONS[0][0])
    blue_bin: RigidObjectCfg = _bin_cfg("blue", PERMUTATIONS[0][1])
    red_bin: RigidObjectCfg = _bin_cfg("red", PERMUTATIONS[0][2])


# ---------------------------------------------------------------------------
# Reset event: draw a bin order for every env
# ---------------------------------------------------------------------------


class shuffle_bins(ManagerTermBase):
    """Place the three bins in the slots of a permutation drawn from ``perm_ids``.

    Draws come from a private RNG seeded with ``env.cfg.seed``, like the lighting
    event, so a seed reproduces the sequence. The drawn id per env is kept in
    ``env.bin_permutation`` (a list), which the state machine and rollout logs can read.
    """

    def __init__(self, cfg: EventTerm, env):
        super().__init__(cfg, env)
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:bin_permutation")
        env.bin_permutation = [cfg.params["perm_ids"][0]] * env.num_envs

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        perm_ids: tuple[int, ...],
        jitter: tuple[float, float] = (0.0, 0.0),
    ):
        ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        # In rollout (course update 12/14) each env carries a counted episode id. Then the order and
        # the bin offsets come from the seed and that id alone, so every checkpoint and every action
        # horizon sees the same bins in episode k, and an auto-reset of an early finisher keeps them.
        # Data collection sets no ids and uses the shared private RNG exactly as before.
        episode_ids = getattr(env, "_rollout_episode_ids", None)
        if episode_ids is not None:
            seed = env.cfg.seed if env.cfg.seed is not None else 0
            rngs = [random.Random(f"{seed}:bin_permutation:{int(episode_ids[e])}") for e in ids.tolist()]
        else:
            rngs = None
        chosen = [(rngs[k] if rngs else self._rng).choice(perm_ids) for k in range(len(ids))]
        for k, env_id in enumerate(ids.tolist()):
            env.bin_permutation[env_id] = chosen[k]
        slots = torch.tensor(BIN_SLOTS, device=env.device, dtype=torch.float32)
        for color_idx, bin_name in enumerate(BIN_NAMES):
            asset: RigidObject = env.scene[bin_name]
            root = asset.data.default_root_state[ids].clone()
            slot_ids = torch.tensor([PERMUTATIONS[p][color_idx] for p in chosen], device=env.device)
            root[:, 0:2] = slots[slot_ids]
            if jitter[0] > 0.0 or jitter[1] > 0.0:
                # Same private RNG as the order, so a seed reproduces positions too.
                offsets = [
                    ((rngs[k] if rngs else self._rng).uniform(-jitter[0], jitter[0]),
                     (rngs[k] if rngs else self._rng).uniform(-jitter[1], jitter[1]))
                    for k in range(len(ids))
                ]
                root[:, 0:2] += torch.tensor(offsets, device=env.device, dtype=root.dtype)
            root[:, 0:3] += env.scene.env_origins[ids]
            asset.write_root_pose_to_sim(root[:, 0:7], env_ids=ids)
            asset.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:13]), env_ids=ids)


def shuffle_bins_event(perm_ids: tuple[int, ...], jitter: tuple[float, float] = (0.0, 0.0)) -> EventTerm:
    return EventTerm(func=shuffle_bins, mode="reset", params={"perm_ids": perm_ids, "jitter": jitter})


# ---------------------------------------------------------------------------
# Success: every block inside the bin of its own color
# ---------------------------------------------------------------------------


def block_in_bin(env, block_name: str, bin_name: str) -> torch.Tensor:
    """(num_envs,) bool: the block root lies inside the bin, in the bin's own frame."""
    bin_obj: RigidObject = env.scene[bin_name]
    block: RigidObject = env.scene[block_name]
    offset = quat_apply_inverse(bin_obj.data.root_quat_w, block.data.root_pos_w - bin_obj.data.root_pos_w)
    inside = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for axis, (low, high) in enumerate((BIN_X_RANGE, BIN_Y_RANGE, BIN_Z_RANGE)):
        inside &= (offset[:, axis] > low) & (offset[:, axis] < high)
    return inside


def blocks_sorted(env) -> torch.Tensor:
    done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for color in COLORS:
        done &= block_in_bin(env, f"{color}_block", f"{color}_bin")
    return done


def sorted_block_count(env) -> torch.Tensor:
    """(num_envs,) int: blocks in the bin of their own color (partial metric, 0..3)."""
    count = torch.zeros(env.num_envs, dtype=torch.int64, device=env.device)
    for color in COLORS:
        count += block_in_bin(env, f"{color}_block", f"{color}_bin").long()
    return count


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    success = DoneTerm(func=blocks_sorted)


@configclass
class ColorSortingEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Sort three blocks into the bins of the same color; the bin order changes every reset."""

    scene: ColorSortingSceneCfg = ColorSortingSceneCfg(env_spacing=15.0)
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "put the bridge, the cylinder and the triangle into the bins of the same color."
    # Bins are tracked too: their start positions record the bin order of each episode.
    tracked_object_names: list[str] = list(BLOCK_NAMES) + list(BIN_NAMES)
    recorded_light_names: list[str] = ["rect_light"]
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}
    # Bin orders drawn at reset and block jitter (m); eval files override these.
    bin_perms: tuple[int, ...] = ADV_PERMS
    block_jitter: float = BLOCK_JITTER
    bin_jitter: tuple[float, float] = BIN_JITTER
    task_description_template: str = (
        "put the {green_block}, the {blue_block} and the {red_block} into the bins of the same color."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60

        self.viewer.eye = (0.8, 0.87, 0.67)
        self.viewer.lookat = (0.4, -1.3, -0.2)
        self.dynamic_reset_gripper_effort_limit = False

        self.scene.robot.init_state.pos = (3.3, 0.35, 0.28)
        self.scene.robot.init_state.rot = (0.707, 0.0, 0.0, 0.707)

        self.scene.front.offset.pos = (3.3, 2.55, 1.1)
        self.scene.front.offset.rot = (0.0, 0.0, -0.58292, -0.81253)
        self.scene.front.offset.convention = "opengl"
        self.scene.front.spawn.focal_length = 55

        self.scene.robot.init_state.joint_pos = {
            "panda_joint1": 0.0,
            "panda_joint2": -math.pi / 4.0,
            "panda_joint3": 0.0,
            "panda_joint4": -3.0 * math.pi / 4.0,
            "panda_joint5": 0.0,
            "panda_joint6": math.pi / 2.0,
            "panda_joint7": math.pi / 4.0,
            "panda_finger_joint1": 0.04,
            "panda_finger_joint2": 0.04,
        }

        parse_usd_and_create_subassets(LIVING_ROOM_USD_PATH, self)

        jitter = {"x": (-self.block_jitter, self.block_jitter), "y": (-self.block_jitter, self.block_jitter), "z": (0.0, 0.0)}
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(pose_ranges={name: dict(jitter) for name in BLOCK_NAMES}, min_distance=0.08),
                shuffle_bins_event(tuple(self.bin_perms), tuple(self.bin_jitter)),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
