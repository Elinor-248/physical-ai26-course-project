"""Method A (color sorting): bin positions as an extra policy input (LeRobot key observation.environment_state).

The order is fixed: green, blue, red bin, each as (x, y). The same scaling is used for training and rollout.
These positions come from the simulator, so a policy that uses them is a diagnostic model, not a vision-only one.
"""
import numpy as np

KEY = "observation.environment_state"
BINS = ("green_bin", "blue_bin", "red_bin")
NAMES = [f"{b}.{axis}" for b in BINS for axis in ("x", "y")]
CENTER = np.array([3.00, 0.825], dtype=np.float32)  # middle of the four v2 slots
SCALE = np.array([0.03, 0.13], dtype=np.float32)    # x: position jitter; y: distance between two slots


def bin_vector(positions) -> np.ndarray:
    """positions: three (x, y[, z]) entries in the order of BINS, relative to the env origin. Returns 6 values."""
    xy = np.stack([np.asarray(p, dtype=np.float32)[:2] for p in positions])
    return ((xy - CENTER) / SCALE).reshape(-1).astype(np.float32)
