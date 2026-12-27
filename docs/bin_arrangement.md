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

## Limits

- It checks where bins stand, not whether the policy uses color. A dataset can pass and still leave a shortcut:
  in layout v2, order 21 is the only training order with green in the far slot and the near slot empty.
- `verify` draws no heatmap for this axis; the counts are in the report and in `findings/`.
