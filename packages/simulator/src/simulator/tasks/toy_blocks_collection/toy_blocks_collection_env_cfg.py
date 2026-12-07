import math
import os

import isaaclab.sim as sim_utils
import torch

from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas import MassPropertiesCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from leisaac.utils.domain_randomization import domain_randomization
from leisaac.utils.general_assets import parse_usd_and_create_subassets
from simulator import ASSETS_ROOT
from simulator.assets.scenes.living_room import LIVING_ROOM_CFG, LIVING_ROOM_USD_PATH
from simulator.utils.domain_randomization import (
    randomize_light_conditions,
    choose_object_reference_forms,
    randomize_objects_apart,
)

from simulator.tasks.template.single_arm_franka_cfg import (
    SingleArmFrankaObservationsCfg,
    SingleArmFrankaTaskEnvCfg,
    SingleArmFrankaTaskSceneCfg,
    SingleArmFrankaTerminationsCfg,
)

LIVING_OBJECTS_ROOT = ASSETS_ROOT / "scenes" / "living_room" / "objects"

# kujiale table_0000 (self-contained; surface convexHull collider). Origin at the
# table's vertical center, so z=0.183 sits the top near ~0.364.
TABLE_USD = str(ASSETS_ROOT / "scenes" / "table_0000" / "table_0000.usd")
TABLE_WORLD_POS: tuple[float, float, float] = (3.3, 1.1, 0.183)

# ---------------------------------------------------------------------------
# V2 data collection batches (see docs/data_log.md).
# Select a batch with the environment variable V2_BATCH=a|b|c before running
# scripts/datagen/generate.py. When V2_BATCH is unset, every value below falls
# back to the V1 defaults, so the original behavior is unchanged.
#   a: same color-to-position layout as the public eval, +/-3 cm jitter
#   b, c: colors rotated across the three eval positions, +/-4 cm jitter
# ---------------------------------------------------------------------------
_EVAL_POS_A = (3.45, 0.82)
_EVAL_POS_B = (3.33, 0.82)
_EVAL_POS_C = (3.39, 0.72)

_V1_BLOCK_XY = {
    "green_block": (3.25, 0.95),
    "blue_block": (3.40, 0.80),
    "red_block": (3.50, 0.90),
}
_V2_BATCHES = {
    "a": {"xy": {"green_block": _EVAL_POS_A, "blue_block": _EVAL_POS_B, "red_block": _EVAL_POS_C}, "jitter": 0.03},
    "b": {"xy": {"green_block": _EVAL_POS_B, "blue_block": _EVAL_POS_C, "red_block": _EVAL_POS_A}, "jitter": 0.04},
    "c": {"xy": {"green_block": _EVAL_POS_C, "blue_block": _EVAL_POS_A, "red_block": _EVAL_POS_B}, "jitter": 0.04},
}

V2_BATCH = os.environ.get("V2_BATCH", "").strip().lower()
if V2_BATCH and V2_BATCH not in _V2_BATCHES:
    raise ValueError(f"V2_BATCH must be one of {sorted(_V2_BATCHES)} or unset, got {V2_BATCH!r}")

if V2_BATCH:
    BLOCK_XY = _V2_BATCHES[V2_BATCH]["xy"]
    BLOCK_JITTER = _V2_BATCHES[V2_BATCH]["jitter"]
    LIGHT_INTENSITY_RANGE = (2500.0, 8000.0)  # same as eval/
    LIGHT_COLOR_TEMPERATURE_RANGE = (3000.0, 6500.0)  # same as eval/
    REFERENCE_WEIGHTS = {"name": 0.5, "color": 0.5}  # same as eval/
    print(f"[V2] batch={V2_BATCH} block_xy={BLOCK_XY} jitter=+/-{BLOCK_JITTER} m")
else:
    BLOCK_XY = _V1_BLOCK_XY
    BLOCK_JITTER = 0.05
    LIGHT_INTENSITY_RANGE = (4500.0, 5500.0)
    LIGHT_COLOR_TEMPERATURE_RANGE = (5300.0, 5900.0)
    REFERENCE_WEIGHTS = {"name": 0.99, "color": 0.01}


def _block_pose_range() -> dict[str, tuple[float, float]]:
    return {"x": (-BLOCK_JITTER, BLOCK_JITTER), "y": (-BLOCK_JITTER, BLOCK_JITTER), "z": (0.0, 0.0)}


# Storage box: 0.36348 (SDF mesh, can't convex hull, object will float on top of the box)
# Cylinder: 0.3849  => turn the mesh from bounding box to convex hull
# triangle: 0.38157 => turn the mesh from bounding box to convex hull
# bridge: 0.39425 => turn the mesh from bounding box to convex hull (original make it collider with tilted)

@configclass
class ToyBlocksCollectionSceneCfg(SingleArmFrankaTaskSceneCfg):
    """Scene configuration for the toy blocks collection task."""

    scene: AssetBaseCfg = LIVING_ROOM_CFG.replace(prim_path="{ENV_REGEX_NS}/Scene")

    # RectLight baked into the scene USD (/root/RectLight), as in eval/; wrap the existing prim so it can be
    # randomized and recorded (recorded_light_names).
    rect_light: AssetBaseCfg = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Scene/RectLight")

    # Static table (no rigid body). Surface collider is convexHull -> objects rest flush.
    table: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Scene/table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_WORLD_POS),
        spawn=sim_utils.UsdFileCfg(usd_path=TABLE_USD),
    )

    green_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/green_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Bridge" / "Bridge.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*BLOCK_XY["green_block"], 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    blue_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/blue_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Cylinder" / "Cylinder.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*BLOCK_XY["blue_block"], 0.45),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
    )

    red_block: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/red_block",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Triangle" / "Triangle.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(*BLOCK_XY["red_block"], 0.45),
            rot=(0.26788, -0.2733, 0.65215, 0.65441),
        ),
    )

    storage_box: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Scene/storage_box",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(3.0, 0.8, 0.36348),
            rot=(0.707, 0.0, 0.0, 0.707),
        ),
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(LIVING_OBJECTS_ROOT / "Storage_Box" / "storage_box.usd"),
            mass_props=MassPropertiesCfg(mass=0.1),
        ),
    )


def toys_in_box(
    env,
    green_block_cfg: SceneEntityCfg,
    blue_block_cfg: SceneEntityCfg,
    red_block_cfg: SceneEntityCfg,
    storage_box_cfg: SceneEntityCfg,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
) -> torch.Tensor:
    """Success: every block root within (x, y, z)_range of the storage box root, in the box's own frame.

    The block offset from the box root is rotated into the box frame, so the ranges follow the box
    when it is rotated (for example yawed by 90 degrees).
    """
    storage_box: RigidObject = env.scene[storage_box_cfg.name]
    box_pos = storage_box.data.root_pos_w
    box_quat = storage_box.data.root_quat_w

    done = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for block_cfg in (green_block_cfg, blue_block_cfg, red_block_cfg):
        block: RigidObject = env.scene[block_cfg.name]
        offset = quat_apply_inverse(box_quat, block.data.root_pos_w - box_pos)
        for axis, (low, high) in enumerate((x_range, y_range, z_range)):
            done = torch.logical_and(done, offset[:, axis] > low)
            done = torch.logical_and(done, offset[:, axis] < high)

    return done


@configclass
class TerminationsCfg(SingleArmFrankaTerminationsCfg):
    """Termination configuration for the toy blocks collection task."""

    success = DoneTerm(
        func=toys_in_box,
        params={
            "green_block_cfg": SceneEntityCfg("green_block"),
            "blue_block_cfg": SceneEntityCfg("blue_block"),
            "red_block_cfg": SceneEntityCfg("red_block"),
            "storage_box_cfg": SceneEntityCfg("storage_box"),
            # Ranges in the storage box's own frame. Footprint relative to its root (measured: x -0.1525..0.1432,
            # y -0.1059..0.1032, i.e. 0.296 m x 0.209 m), shrunk by 1 cm on every side so a block must be
            # inside the walls. z: above the box root (box bottom) and below it + 11 cm (box is 0.109 m tall).
            "x_range": (-0.1425, 0.1332),
            "y_range": (-0.0959, 0.0932),
            "z_range": (0.0, 0.11),
        },
    )


@configclass
class ToyBlocksCollectionEnvCfg(SingleArmFrankaTaskEnvCfg):
    """Configuration for the toy blocks collection task environment."""

    scene: ToyBlocksCollectionSceneCfg = ToyBlocksCollectionSceneCfg(env_spacing=15.0)  # kitchen is 12.1 m x 7.0 m; envs must not overlap
    observations: SingleArmFrankaObservationsCfg = SingleArmFrankaObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    task_description: str = "pick up the bridge, the cylinder and the triangle and place them into the storage box."  # set from the template
    tracked_object_names: list[str] = ["green_block", "blue_block", "red_block"]
    fixed_object_names: list[str] = ["storage_box"]
    recorded_light_names: list[str] = ["rect_light"]
    # Object Properties axis (STAR-Gen S-PROP): how the task text refers to each object, {form: phrase}.
    # The objects never change; only the words do. "name" refers by name, "color" by color only.
    # reference_weights sets how often each form is used (one form per episode, for every object).
    object_references: dict[str, dict[str, str]] = {
        "green_block": {"name": "bridge", "color": "green object"},
        "blue_block": {"name": "cylinder", "color": "blue object"},
        "red_block": {"name": "triangle", "color": "red object"},
    }
    reference_weights: dict[str, float] = dict(REFERENCE_WEIGHTS)
    task_description_template: str = "pick up the {green_block}, the {blue_block} and the {red_block} and place them into the storage box."

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 60  # graded episode length for this task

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

        domain_randomization(
            self,
            random_options=[
                # Resample when two blocks land closer than 8 cm (they would overlap).
                randomize_objects_apart(
                    pose_ranges={
                        "green_block": _block_pose_range(),
                        "blue_block": _block_pose_range(),
                        "red_block": _block_pose_range(),
                    },
                    min_distance=0.08,
                ),
                # The scene's RectLight, the light the evaluation files randomize. Choose the ranges your data
                # should cover; the evaluation files use intensity 2500-8000 and 3000-6500 K.
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=LIGHT_INTENSITY_RANGE,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=LIGHT_COLOR_TEMPERATURE_RANGE,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )

