# Bin Arrangement axis (Advanced Level color sorting task)

This axis extends the [data-verification tool](data_verification.md) to the color sorting task. The three colored
bins change places in every episode, and some orders are held out to test whether the policy uses color. The three
course axes look at one object or light at a time, so they cannot check the joint order of the bins. This axis does.

## What it checks

| Rule | Severity | Where |
|---|---|---|
| Every episode has the initial position of every bin | Violation | `shapes.ttl`, `BinRecordedShape` |
| Every bin is within the tolerance of a slot | Violation | `BinInSlotShape` |
| No two bins share a slot | Violation | `OneBinPerSlotShape` |
| **No held-out arrangement is in the dataset** | Violation | `HeldOutArrangementShape` |
| Every other arrangement has at least `minEpisodesPerArrangement` episodes | Violation | `ArrangementCoverageShape` |

All five are SHACL rules (`packages/data_verification/src/data_verification/axes/bin_arrangement/`). Python only
counts the episodes for the report and judges rollout runs. `ingest` needs no change: the recorder already writes
the bins as `object_position.<bin>`.

Arrangement ids follow `itertools.permutations` over the slots, with the bins in `cp:binOrder` (green, blue, red).
They are the ids of `color_sorting_env_cfg.py` and `A_tools/scan_bin_perms.py`.

## Vocabulary (`ontology.ttl`)

```text
BinArrangementAxis ─ hasRequirement ▶ BinArrangementRequirement (slotToleranceX/Y, heldOutArrangement, minEpisodesPerArrangement)
├─ hasBin  ▶ Bin  (binName, binOrder)
├─ hasSlot ▶ Slot (slotIndex, slotX, slotY)
└┄ hasArrangement ▶ BinArrangement (index, arrangementLabel, heldOut, episodeCount)      derived by verify
       └┄ hasAssignment ▶ SlotAssignment ─ ofBin ▶ Bin, inSlot ▶ Slot
Comparison ┄ hasPlacement ▶ ArrangementPlacement (covered) ─ ofRun ▶ Run, inArrangement ▶ BinArrangement
```

## Specs

`specs/color_sorting/bin_arrangement.ttl` is the template. The filled-in specs:

| Spec (`my_specs/`) | Dataset | Slots | Tolerance x / y | Held out | Minimum |
|---|---|---|---|---|---|
| `bin_arrangement_v1.ttl` | `colorsort_sm_v1` | 3 | 1 cm / 1 cm (bins do not move) | 5 | 2 |
| `bin_arrangement_v2.ttl` | `colorsort_sm_v2` | 4 | 3.5 cm / 1.5 cm (jitter + 5 mm) | 2, 10, 13, 23 | 2 |
| `bin_arrangement_v3.ttl` | `colorsort_sm_v3` | 4 | 3.5 cm / 1.5 cm | 10, 13, 23 | 2 |

The minimum of 2 matches the group's other specs. These specs were written after the datasets were recorded and
the models trained, so they document the data; they did not guide its collection.

## Use

```bash
uv run python scripts/store.py ingest --dataset datasets/PhysicalTIIPM/colorsort_sm_v2
uv run python scripts/store.py verify --store stores/colorsort_sm_v2 --spec my_specs/bin_arrangement_v2.ttl
uv run python scripts/store.py compare --store stores/colorsort_sm_v2 --spec my_specs/bin_arrangement_v2.ttl \
    --rollout-log C_analysis/results/ADV2/20261225-003156.jsonl
```

`compare` calls a run covered when the dataset has enough episodes of its arrangement, so its "in distribution vs
outside" line is the success rate on seen vs. held-out orders.

Tests: `tests/test_bin_arrangement.py`.

## Results (2026-12-27)

`verify` on the recorded datasets, with the specs above and the group's object pose and lighting specs
(`object_pose_public_v1.ttl`, `lighting_eval_v1.ttl`). All nine checks are met.

| Dataset | Episodes | Training arrangements covered | Held-out episodes | Block position cells | Lighting cells |
|---|---|---|---|---|---|
| `colorsort_sm_v1` @5dc029d3 | 89 | 5/5 | 0 | 12/12 | 9/9 |
| `colorsort_sm_v2` @4eaefe4c | 107 | 20/20 | 0 | 12/12 | 9/9 |
| `colorsort_sm_v3` (v2 + 22 episodes of order 2) | 129 | 21/21 | 0 | 12/12 | 9/9 |

v3 was checked on its tables (episode, position, lighting), joined again from the two source datasets.

`compare` on the rollout logs, 102K checkpoints, horizon 100:

| Model | Rollouts (`C_analysis/results/`) | Covered arrangements | Uncovered arrangements |
|---|---|---|---|
| v1 | ADV1: 20261218-070825, -072740 | 18/20 | 0/20 |
| v2 | ADV2: 20261224-235808, 20261225-001506, -003156 | 10/20 | 5/40 |
| v3 | ADV3: 20261225-151309, -145019, -162018 | 12/25 | 3/35 |

The datasets meet their specs, yet success drops on arrangements they do not contain. The checks rule out leaked
or missing orders as an explanation; they do not show what the policy uses instead.

## Limits

- It checks where bins stand, not whether the policy uses color. A dataset can pass and still leave a shortcut:
  in layout v2, order 21 is the only training order with green in the far slot and the near slot empty.
- `verify` draws no heatmap for this axis; the counts are in the report and in `findings/`.
