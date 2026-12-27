"""Bin Arrangement axis: arrangements derived from the spec, dataset episodes per arrangement, and the arrangement of each rollout run.

An arrangement assigns every bin its own slot. Arrangements are numbered like
``itertools.permutations(range(number of slots), number of bins)``, with the
bins in cp:binOrder and the slots by cp:slotIndex; this is the order id used by
``color_sorting_env_cfg.py`` and ``A_tools/scan_bin_perms.py``.

A bin is in a slot when it is within slotToleranceX and slotToleranceY of the
slot's center. The rules on the dataset (no held-out arrangement, enough
episodes of every other one) are SHACL (``shapes.ttl``); this module counts the
episodes for the report and judges rollout runs. A run is covered when the
dataset has at least minEpisodesPerArrangement episodes of its arrangement.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from rdflib import RDF, Graph, Literal, URIRef

from ...graph import CP, index_literal
from ...grid import dec
from ...verifier import AxisCheck, AxisComparison, Finding, ReportTable, pct, rate


def arrangement_count(slots: int, bins: int) -> int:
    return math.perm(slots, bins)


@dataclass
class Requirement:
    iri: URIRef
    bins: list[tuple[URIRef, str]]
    slots: list[tuple[URIRef, Decimal, Decimal]]
    tol_x: Decimal
    tol_y: Decimal
    held_out: set[int]
    min_episodes: int

    @property
    def arrangements(self) -> list[tuple[int, ...]]:
        """Arrangement id -> slot index of each bin."""
        return list(itertools.permutations(range(len(self.slots)), len(self.bins)))

    def slot_of(self, x: Decimal, y: Decimal) -> int | None:
        inside = [k for k, (_, sx, sy) in enumerate(self.slots) if abs(x - sx) <= self.tol_x and abs(y - sy) <= self.tol_y]
        return inside[0] if len(inside) == 1 else None

    def arrangement_of(self, positions: dict[str, tuple[Decimal, Decimal]]) -> int | None:
        """The arrangement id, or None when a bin is missing, in no slot, or shares a slot."""
        if any(name not in positions for _, name in self.bins):
            return None
        slots = tuple(self.slot_of(*positions[name]) for _, name in self.bins)
        return None if None in slots or len(set(slots)) != len(slots) else self.arrangements.index(slots)

    def label(self, k: int) -> str:
        """The bins from slot 0 on, e.g. 'empty, red, blue, green'."""
        at = {slot: name.removesuffix("_bin") for slot, (_, name) in zip(self.arrangements[k], self.bins)}
        return ", ".join(at.get(s, "empty") for s in range(len(self.slots)))

    def arrangement_iri(self, k: int) -> URIRef:
        return URIRef(f"{self.iri}/arrangement/{k}")


def _requirement(graph: Graph, req: URIRef) -> Requirement:
    bins = sorted(graph.objects(req, CP.hasBin), key=lambda b: int(graph.value(b, CP.binOrder)))
    slots = sorted(graph.objects(req, CP.hasSlot), key=lambda s: int(graph.value(s, CP.slotIndex)))
    return Requirement(
        req,
        [(b, str(graph.value(b, CP.binName))) for b in bins],
        [(s, dec(graph.value(s, CP.slotX)), dec(graph.value(s, CP.slotY))) for s in slots],
        dec(graph.value(req, CP.slotToleranceX)),
        dec(graph.value(req, CP.slotToleranceY)),
        {int(v) for v in graph.objects(req, CP.heldOutArrangement)},
        int(graph.value(req, CP.minEpisodesPerArrangement)),
    )


def requirements(graph: Graph, dataset: URIRef) -> list[Requirement]:
    nodes = {
        req
        for axis in graph.objects(dataset, CP.hasGeneralizationAxis)
        for req in graph.objects(axis, CP.hasRequirement)
        if (req, RDF.type, CP.BinArrangementRequirement) in graph
    }
    return [_requirement(graph, req) for req in sorted(nodes)]


def required_bins(graph: Graph, dataset: URIRef) -> set[str]:
    return {name for req in requirements(graph, dataset) for _, name in req.bins}


def expand_arrangements(spec: Graph) -> None:
    """Add every arrangement with its slot assignments and whether it is held out."""
    for node in list(spec.subjects(RDF.type, CP.BinArrangementRequirement)):
        req = _requirement(spec, node)
        for k, slots in enumerate(req.arrangements):
            arrangement = req.arrangement_iri(k)
            spec.add((node, CP.hasArrangement, arrangement))
            spec.add((arrangement, RDF.type, CP.BinArrangement))
            spec.add((arrangement, CP["index"], index_literal(k)))
            spec.add((arrangement, CP.arrangementLabel, Literal(req.label(k))))
            spec.add((arrangement, CP.heldOut, Literal(k in req.held_out)))
            for (bin_node, _), slot in zip(req.bins, slots):
                assignment = URIRef(f"{arrangement}/assignment/{int(spec.value(bin_node, CP.binOrder))}")
                spec.add((arrangement, CP.hasAssignment, assignment))
                spec.add((assignment, RDF.type, CP.SlotAssignment))
                spec.add((assignment, CP.ofBin, bin_node))
                spec.add((assignment, CP.inSlot, req.slots[slot][0]))


def positions_of(graph: Graph, owner: URIRef) -> dict[str, tuple[Decimal, Decimal]]:
    """Object name -> (x, y) at the start of an episode or run."""
    result = {}
    for obj in graph.objects(owner, CP.hasTaskObject):
        position = graph.value(obj, CP.hasPosition)
        if position is not None:
            result[str(graph.value(obj, CP.name))] = (dec(graph.value(position, CP.positionX)), dec(graph.value(position, CP.positionY)))
    return result


def episode_counts(graph: Graph, dataset: URIRef, req: Requirement) -> Counter:
    """Arrangement id (None: no valid arrangement) -> number of episodes."""
    return Counter(req.arrangement_of(positions_of(graph, e)) for e in graph.objects(dataset, CP.hasEpisode))


# ---- Dataset check -----------------------------------------------------------


@dataclass
class ArrangementCoverage:
    req: Requirement
    counts: Counter

    @property
    def training(self) -> list[int]:
        return [k for k in range(len(self.req.arrangements)) if k not in self.req.held_out]

    @property
    def covered(self) -> int:
        return sum(self.counts[k] >= self.req.min_episodes for k in self.training)

    @property
    def leaked(self) -> int:
        return sum(self.counts[k] for k in self.req.held_out)

    def status(self, k: int) -> str:
        if k in self.req.held_out:
            return "NOT met" if self.counts[k] else "ok"
        return "ok" if self.counts[k] >= self.req.min_episodes else "NOT met"


@dataclass
class ArrangementCheck(AxisCheck):
    coverage: list[ArrangementCoverage] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for c in self.coverage:
            lines.append(
                f"[bin arrangements] {len(c.req.bins)} bins in {len(c.req.slots)} slots: covered {c.covered}/{len(c.training)} "
                f"training arrangements (>= {c.req.min_episodes} each); {c.leaked} episode(s) of {len(c.req.held_out)} held-out arrangement(s)"
            )
            width = max(len(c.req.label(k)) for k in range(len(c.req.arrangements)))
            lines.append(f"  id  {'slot 0 .. ' + str(len(c.req.slots) - 1):<{width}}  episodes  rule")
            for k in range(len(c.req.arrangements)):
                rule = "held out, 0" if k in c.req.held_out else f">= {c.req.min_episodes}"
                lines.append(f"  {k:>2}  {c.req.label(k):<{width}}  {c.counts[k]:>8}  {rule:<11}  {c.status(k)}")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        return [
            ReportTable(
                "Bin arrangements: episodes per arrangement",
                ["Id", "Slot 0 .. last", "Episodes", "Rule", "Status"],
                [
                    [str(k), c.req.label(k), str(c.counts[k]), "held out: 0" if k in c.req.held_out else f">= {c.req.min_episodes}", c.status(k)]
                    for k in range(len(c.req.arrangements))
                ],
                [f"{c.covered}/{len(c.training)} training arrangements covered; {c.leaked} held-out episode(s)"],
            )
            for c in self.coverage
        ]


def check_arrangements(graph: Graph, dataset: URIRef, axis: str) -> ArrangementCheck:
    """Counts for the report and the store; the findings come from the SHACL rules."""
    result = ArrangementCheck(axis)
    for req in requirements(graph, dataset):
        coverage = ArrangementCoverage(req, episode_counts(graph, dataset, req))
        result.coverage.append(coverage)
        for k in range(len(req.arrangements)):
            result.derived.add((req.arrangement_iri(k), CP.episodeCount, index_literal(coverage.counts[k])))
    return result


# ---- Rollout comparison ------------------------------------------------------


@dataclass
class ArrangementRuns:
    k: int
    episodes: int
    covered: bool
    runs: int = 0
    successes: int = 0


@dataclass
class RequirementRuns:
    req: Requirement
    rows: list[ArrangementRuns] = field(default_factory=list)
    unplaced: int = 0
    """Runs whose bins form no arrangement of the spec; never covered."""


@dataclass
class ArrangementComparison(AxisComparison):
    requirements: list[RequirementRuns] = field(default_factory=list)

    def lines(self) -> list[str]:
        lines = []
        for r in self.requirements:
            covered = [row for row in r.rows if row.covered]
            other = [row for row in r.rows if not row.covered]
            total = sum(row.runs for row in r.rows) + r.unplaced
            n = sum(row.runs for row in covered)
            lines.append(f"[bin arrangements] {len(r.rows)} arrangement(s) used; covered: {n}/{total} runs ({pct(n, total)})")
            lines.append(
                f"  success: {rate(sum(x.successes for x in covered), n)} covered vs "
                f"{rate(sum(x.successes for x in other), sum(x.runs for x in other))} not covered"
            )
            for row in r.rows:
                lines.append(
                    f"  id {row.k:>2} ({r.req.label(row.k)}): {rate(row.successes, row.runs)} succeeded, "
                    f"{row.episodes} dataset episode(s), {'covered' if row.covered else 'uncovered'}"
                )
            if r.unplaced:
                lines.append(f"  {r.unplaced} run(s) whose bins match no arrangement of the spec")
            lines.append("")
        return lines

    def tables(self) -> list[ReportTable]:
        return [
            ReportTable(
                "Bin arrangements: rollout runs",
                ["Id", "Slot 0 .. last", "Dataset episodes", "Success", "Coverage"],
                [[str(x.k), r.req.label(x.k), str(x.episodes), rate(x.successes, x.runs), "seen" if x.covered else "unseen"] for x in r.rows],
                [f"{r.unplaced} run(s) whose bins match no arrangement of the spec"] if r.unplaced else [],
            )
            for r in self.requirements
        ]

    def hint_lines(self) -> list[str]:
        lines = [
            f"  id {x.k} ({r.req.label(x.k)}): "
            + (
                "held out on purpose; keep it out of the training data"
                if x.k in r.req.held_out
                else f"record more episodes (has {x.episodes}, needs {r.req.min_episodes})"
            )
            for r in self.requirements
            for x in r.rows
            if not x.covered
        ]
        return ["Bin arrangements the dataset does not cover:", *lines, ""] if lines else []


def compare_arrangements(graph: Graph, rollout: URIRef, dataset: URIRef, comparison: URIRef, axis: str) -> ArrangementComparison:
    result = ArrangementComparison(axis, {})
    reqs = requirements(graph, dataset)
    if not reqs:
        result.errors.append("The spec has no bin arrangement requirement; nothing to compare")
        return result
    runs = {}
    for run in graph.objects(rollout, CP.hasRun):
        status = str(graph.value(run, CP.status))
        if status in ("succeeded", "failed"):
            runs[int(graph.value(run, CP["index"]))] = (run, status == "succeeded", positions_of(graph, run))
    result.run_covered = {index: True for index in runs}
    for n, req in enumerate(reqs):
        counts = episode_counts(graph, dataset, req)
        rows: dict[int, ArrangementRuns] = {}
        block = RequirementRuns(req)
        for index, (run, success, positions) in sorted(runs.items()):
            k = req.arrangement_of(positions)
            covered = k is not None and counts[k] >= req.min_episodes
            if k is None:
                block.unplaced += 1
            else:
                row = rows.setdefault(k, ArrangementRuns(k, counts[k], covered))
                row.runs += 1
                row.successes += success
            if not covered:
                result.run_covered[index] = False
            placement = URIRef(f"{comparison}/arrangement/{n}/{index}")
            result.derived.add((comparison, CP.hasPlacement, placement))
            result.derived.add((placement, RDF.type, CP.ArrangementPlacement))
            result.derived.add((placement, CP.ofRun, run))
            result.derived.add((placement, CP.ofRequirement, req.iri))
            result.derived.add((placement, CP.covered, Literal(covered)))
            if k is not None:
                result.derived.add((placement, CP.inArrangement, req.arrangement_iri(k)))
        block.rows = [rows[k] for k in sorted(rows)]
        result.requirements.append(block)
        uncovered = [x for x in block.rows if not x.covered]
        if uncovered or block.unplaced:
            n_runs = sum(x.runs for x in uncovered) + block.unplaced
            result.findings.append(
                Finding(
                    "Warning",
                    f"{n_runs} run(s) used a bin arrangement the dataset does not cover ({sum(x.runs - x.successes for x in uncovered)} of the placed ones failed)",
                    [str(req.arrangement_iri(x.k)) for x in uncovered],
                    axis,
                )
            )
    return result
