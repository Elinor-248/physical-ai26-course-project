"""Paired comparison of two layout v2 rollouts that used the same initial states (same eval file and seed).

    python C_analysis/adv_compare.py --old OLD.jsonl OLD.csv --new NEW.jsonl NEW.csv

Prints success and correct placements per block for both models, the exact McNemar p-value for each, and the
block outcomes per bin order. Block outcomes come from adv_summary.py. The p-values are not corrected for
multiple comparisons.
"""
import argparse
import os
import sys
from collections import Counter
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adv_summary as A

LAY = A.LAYOUTS["v2"]


def load(jsonl, trace):
    _, episodes = A.read_rollout(jsonl)
    traces, out = A.read_trace(trace), {}
    for e, r in episodes.items():
        pos = r["factors"]["object_position"]
        bins = {f"{c}_bin": pos[f"{c}_bin"] for c in A.COLORS}
        ok, res = r["status"] == "succeeded", {}
        for c in A.COLORS:
            if ok:
                res[c] = "correct"
            elif e not in traces:
                res[c] = "no_trace"
            else:
                kind, into = A.block_outcome(c, traces[e], bins, LAY["rot"])
                res[c] = f"in {into} bin" if into else kind
        out[e] = (ok, pos, res, A.perm_id(bins, LAY))
    return out


def mcnemar(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def compare(old, new):
    eps = sorted(set(old) & set(new))
    gap = lambda e: max(abs(p - q) for k in old[e][1] for p, q in zip(old[e][1][k], new[e][1][k]))
    print(f"episodes {len(eps)}, same initial positions (within 2 mm): {sum(gap(e) < 0.002 for e in eps)}/{len(eps)}")
    tests = [("success", lambda v: v[0])] + [(f"{c} correct", lambda v, c=c: v[2][c] == "correct") for c in A.COLORS]
    for name, f in tests:
        lost = sum(f(old[e]) and not f(new[e]) for e in eps)
        won = sum(f(new[e]) and not f(old[e]) for e in eps)
        print(f"{name:<14} old {sum(f(old[e]) for e in eps):>2}  new {sum(f(new[e]) for e in eps):>2}"
              f"   lost {lost}, gained {won}, McNemar p = {mcnemar(lost, won):.3f}")
    for pid in sorted({new[e][3] for e in eps}):
        g = [e for e in eps if new[e][3] == pid]
        print(f"order {pid} {LAY['perms'][pid]}, {len(g)} episodes: success {sum(old[e][0] for e in g)} -> {sum(new[e][0] for e in g)}")
        for c in A.COLORS:
            t = lambda d: ", ".join(f"{k} x{n}" for k, n in Counter(d[e][2][c] for e in g).most_common())
            print(f"    {c:<6} {t(old)}  ->  {t(new)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", nargs=2, required=True, metavar=("JSONL", "CSV"))
    ap.add_argument("--new", nargs=2, required=True, metavar=("JSONL", "CSV"))
    a = ap.parse_args()
    compare(load(*a.old), load(*a.new))
