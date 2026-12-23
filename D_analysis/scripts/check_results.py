"""Check the reported aggregates and render a figure. No simulator required."""
from pathlib import Path
import csv
from math import comb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "results"
def read(stage, name):
    with (root / stage / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))

fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), layout="constrained")
for row, stage in enumerate(["D2", "D3"]):
    jobs, colors = read(stage, "task"), read(stage, "colors")
    base = int(jobs[0]["success_n"])
    for job in jobs:
        h = job["horizon"]
        blocks = [r for r in colors if r["horizon"] == h]
        assert {r["color"] for r in blocks} == {"red", "green", "blue"}
        assert sum(int(r["empty_n"]) for r in blocks) == int(job["empty_closes"])
        for r in blocks:
            assert int(r["first_lift_n"]) + int(r["first_failed_n"]) == int(r["attempted_n"])
            assert int(r["recovered_n"]) <= int(r["first_failed_n"])
        a, b = int(job["fail_to_pass"]), int(job["pass_to_fail"])
        assert base + a - b == int(job["success_n"])
        assert b <= base and a <= int(job["n"]) - base
        if h != "100":
            p = min(1, 2 * sum(comb(a+b, k) for k in range(min(a,b)+1)) / 2**(a+b))
            print(f"{stage} {h} vs 100, exact two-sided McNemar p = {p:.5f}")
    for ax, metric, title in zip(axes[row], ["success_n","empty_closes"],
                                 ["Tasks completed / 20","Suspected empty closes"]):
        bars = ax.barh([j["horizon"]+" steps" for j in jobs], [int(j[metric]) for j in jobs],
                       color=["#087b70" if j["horizon"]=="50" else "#345379" for j in jobs])
        ax.set_xlim(0, 22 if metric=="success_n" else 91)
        ax.invert_yaxis()
        ax.bar_label(bars, padding=4)
        ax.set_title(stage+"   |   "+title, loc="left", fontsize=11, weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks([])
fig.suptitle("ACT V2 68K    /    Historical paired replays", weight="bold")
fig.savefig(root / "replay.png", dpi=170)
