"""Bin Arrangement axis (Advanced Level color sorting task): which bin stands in which slot, and are the held-out orders absent?

Files:
  ontology.ttl        BinArrangementAxis, its requirement, slots, arrangements, run placements
  shapes.ttl          SHACL rules on the dataset (bins recorded and in slots, no held-out order, orders covered, spec well-formed)
  rollout_shapes.ttl  SHACL rules on a rollout (every finished run has the bins)
  coverage.py         arrangements (spec load), episode counts (verify) and run placements (compare)

The bins' positions are the ordinary object_position.<bin> columns, so ingest needs nothing extra.
"""

from __future__ import annotations

from rdflib import Graph, URIRef

from ...graph import CP
from ...spec_template import number, todo_fields, value_type_errors
from ...verifier import AxisCheck, AxisComparison, Verifier
from .coverage import arrangement_count, check_arrangements, compare_arrangements, expand_arrangements, required_bins

_NUMBER_FIELDS = [CP.slotX, CP.slotY, CP.slotToleranceX, CP.slotToleranceY]
_WHOLE_FIELDS = [CP.binOrder, CP.slotIndex, CP.heldOutArrangement, CP.minEpisodesPerArrangement]


class BinArrangementVerifier(Verifier):
    name = "bin_arrangement"
    axis_class = CP.BinArrangementAxis
    package = __name__

    def spec_errors(self, spec: Graph) -> list[str]:
        if not any(spec.subjects(None, CP.BinArrangementAxis)):
            return []
        label = lambda n: spec.value(n, CP.binName)  # noqa: E731
        todo = todo_fields(spec, label)
        if todo:
            return ["Spec still has TODO values: " + ", ".join(todo)]
        errors = value_type_errors(spec, _NUMBER_FIELDS, _WHOLE_FIELDS, label)
        if errors:
            return errors
        reqs = list(spec.subjects(None, CP.BinArrangementRequirement))
        if not reqs:
            return ["Spec declares no cp:BinArrangementRequirement; nothing to check"]
        for req in reqs:
            bins, slots = list(spec.objects(req, CP.hasBin)), list(spec.objects(req, CP.hasSlot))
            for kind, nodes, prop in (("bin", bins, CP.binOrder), ("slot", slots, CP.slotIndex)):
                order = sorted(v for v in (number(spec, n, prop) for n in nodes) if v is not None)
                if order != list(range(len(nodes))):
                    errors.append(f"{req}: every {kind} needs its own cp:{prop.split('#')[-1]}, numbered 0..{len(nodes) - 1}")
            names = [str(spec.value(b, CP.binName)) for b in bins]
            if len(set(names)) != len(names) or "None" in names:
                errors.append(f"{req}: every bin needs its own cp:binName")
            if any(number(spec, s, p) is None for s in slots for p in (CP.slotX, CP.slotY)):
                errors.append(f"{req}: every slot needs one cp:slotX and one cp:slotY")
            if not 1 <= len(bins) <= len(slots):
                errors.append(f"{req}: needs at least one bin and at least as many slots as bins, got {len(bins)} bin(s), {len(slots)} slot(s)")
                continue
            total = arrangement_count(len(slots), len(bins))
            for value in spec.objects(req, CP.heldOutArrangement):
                if not 0 <= int(value) < total:
                    errors.append(f"{req}: heldOutArrangement must be in 0..{total - 1}, got {value}")
            for prop, low in ((CP.slotToleranceX, 0), (CP.slotToleranceY, 0), (CP.minEpisodesPerArrangement, 1)):
                value = number(spec, req, prop)
                if value is None:
                    errors.append(f"{req}: needs exactly one cp:{prop.split('#')[-1]}")
                elif value < low or (low == 0 and value == 0):
                    errors.append(f"{req}: {prop.split('#')[-1]} must be {'at least 1' if low else 'greater than 0'}, got {value:g}")
        return sorted(errors)

    def derive_spec(self, spec: Graph) -> None:
        expand_arrangements(spec)

    def dataset_errors(self, graph: Graph, dataset: URIRef) -> list[str]:
        recorded = {str(n) for n in graph.objects(dataset, CP.recordedObject)}
        return [
            f"Dataset has no 'object_position.{name}' column, which the spec requires (list the bin in the task's tracked_object_names)"
            for name in sorted(required_bins(graph, dataset) - recorded)
        ]

    def check(self, graph: Graph, dataset: URIRef) -> AxisCheck:
        return check_arrangements(graph, dataset, self.name)

    def compare(self, graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef) -> AxisComparison:
        return compare_arrangements(graph, rollout, dataset, comparison, self.name)
