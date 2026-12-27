"""Bin Arrangement axis through the store, on synthetic LeRobot v3 layouts (no simulator)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_verification import StoreError, compare_store, format_check, format_comparison, ingest_dataset, load_spec, verify_store

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "my_specs" / "bin_arrangement_v2.ttl"
SLOT_Y = (0.63, 0.76, 0.89, 1.02)
PERMS = list(itertools.permutations(range(4), 3))
HELD_OUT = (2, 10, 13, 23)
TRAINING = [k for k in range(24) if k not in HELD_OUT]
COLORS = ("green", "blue", "red")


def bins(order: int, dx: float = 0.03, dy: float = -0.01) -> dict[str, list[float]]:
    return {f"{c}_bin": [3.0 + dx, SLOT_Y[s] + dy, 0.363] for c, s in zip(COLORS, PERMS[order])}


def write_dataset(root: Path, episodes: list[dict[str, list[float]]]) -> Path:
    names = [f"{c}_bin" for c in COLORS]
    features = {f"object_position.{n}": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]} for n in names}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "features": features}))
    pq.write_table(pa.table({"task_index": [0], "__index_level_0__": ["sort"]}), root / "meta" / "tasks.parquet")
    rows = [(i, frame, e) for i, e in enumerate(episodes) for frame in range(2)]
    table = {"episode_index": [r[0] for r in rows], "frame_index": [r[1] for r in rows], "task_index": [0] * len(rows)}
    for n in names:
        table[f"object_position.{n}"] = pa.array([r[2][n] for r in rows], type=pa.list_(pa.float32()))
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(table), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def check(tmp_path: Path, episodes, spec: Path = SPEC):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", episodes), tmp_path / "stores")
    (report,) = verify_store(store, [spec]).checks
    return store, report


def test_complete_dataset_passes(tmp_path):
    _, report = check(tmp_path, [bins(k) for k in TRAINING for _ in range(2)])
    assert report.passed, format_check(report)
    assert "covered 20/20 training arrangements" in format_check(report)
    assert not report.warnings


def test_held_out_and_missing_orders_are_violations(tmp_path):
    """Order 23 leaks in, order 21 (its red/blue swap) has one episode, order 0 has none."""
    episodes = [bins(k) for k in TRAINING if k not in (0, 21) for _ in range(2)] + [bins(21), bins(23)]
    _, report = check(tmp_path, episodes)
    messages = sorted(v.message for v in report.violations)
    assert messages == [
        "Arrangement 0 (green, blue, red, empty) has 0 episode(s); needs at least 2",
        "Arrangement 21 (empty, blue, red, green) has 1 episode(s); needs at least 2",
        f"Held-out arrangement 23 (empty, red, blue, green) is in the training data: episode {len(episodes) - 1}",
    ]


def test_bin_outside_slots_and_shared_slot(tmp_path):
    good = [bins(k) for k in TRAINING for _ in range(2)]
    outside = {**bins(0), "red_bin": [3.0, 0.70, 0.363]}
    shared = {**bins(0), "red_bin": bins(0)["blue_bin"]}
    _, report = check(tmp_path, [*good, outside, shared])
    messages = " | ".join(v.message for v in report.violations)
    assert "bin 'red_bin' at (3.0, 0.7) is in no slot" in messages
    assert "bins 'blue_bin' and 'red_bin' are both in slot 1" in messages
    assert len(report.violations) == 2


@pytest.mark.parametrize(
    "old, new, expected",
    [
        ("cp:heldOutArrangement 2 , 10 , 13 , 23", "cp:heldOutArrangement 24", "must be in 0..23"),
        ("cp:slotToleranceX 0.035", 'cp:slotToleranceX "TODO"', "TODO"),
        ("cp:minEpisodesPerArrangement 2", "cp:minEpisodesPerArrangement 0", "at least 1"),
        ("cp:slotIndex 3", "cp:slotIndex 2", "numbered 0..3"),
    ],
)
def test_bad_specs_are_rejected(tmp_path, old, new, expected):
    text = SPEC.read_text()
    assert old in text
    spec = tmp_path / "bad.ttl"
    spec.write_text(text.replace(old, new))
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", [bins(0)]), tmp_path / "stores")
    with pytest.raises(StoreError, match=expected):
        load_spec(store, spec)


def test_shipped_template_is_all_todo(tmp_path):
    store, _ = ingest_dataset(write_dataset(tmp_path / "ds", [bins(0)]), tmp_path / "stores")
    with pytest.raises(StoreError, match="TODO"):
        load_spec(store, ROOT / "specs" / "color_sorting" / "bin_arrangement.ttl")


def test_compare_separates_held_out_runs(tmp_path):
    store, _ = check(tmp_path, [bins(k) for k in TRAINING for _ in range(2)])
    log = tmp_path / "20261227-000000.jsonl"
    lines = [{"type": "header", "version": 1, "eval_file": "e.py", "eval_sha256": "0" * 64, "seed": 42}]
    for i, (order, status) in enumerate([(21, "succeeded"), (21, "failed"), (23, "failed"), (23, "failed")]):
        lines.append({"type": "episode", "episode": i, "status": status, "factors": {"object_position": bins(order)}})
    log.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    (comparison,) = compare_store(store, [SPEC], [log]).comparisons
    assert comparison.passed, comparison.errors
    assert comparison.inside_runs == [0, 1]
    text = format_comparison(comparison)
    assert "success 1/2 in distribution vs 0/2 outside" in text
    assert "held out on purpose" in text
