"""Reproduce the Entry ACT V2 loss plot from the original GitHub training log.
Usage: python reproduce_entry_loss.py PATH_TO_TRAINING_LOG
Requires Matplotlib. No GPU, credentials, or training run needed.
"""
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

PATTERN = (
    r"Training:[^\r\n]*?\s(\d+)/68000[^\r\n]*?INFO "
    r"[^\r\n]*?\bstep:[\d.K]+\s+smpl:[^\r\n]+?\bloss:([\d.]+)"
)

def load_log(path):
    # The logger rounds steps when it uses K. Read the full progress
    # counter as a cross-check and assign steps on the 100-step cadence.
    log = Path(path).read_bytes().decode()
    observed = [(int(s), float(v)) for s, v in re.findall(PATTERN, log)]
    assert len(observed) == 680, f"Expected 680 records, got {len(observed)}"
    steps = list(range(100, 68001, 100))
    assert all(expected - shown in (0, 1)
               for expected, (shown, _) in zip(steps, observed))
    loss = [v for _, v in observed]
    assert loss[0] == 11.470 and loss[-1] == 0.044
    return list(zip(steps, loss))

def draw(pairs):
    steps, loss = zip(*pairs)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#213547"})
    fig, ax = plt.subplots(figsize=(7.4, 4.25), layout="constrained")
    ax.semilogy(steps, loss, color="#086b7b", linewidth=1.65)
    ax.scatter([steps[0], steps[-1]], [loss[0], loss[-1]],
               color="#086b7b", s=25, zorder=3)
    ax.annotate("11.470", (steps[0], loss[0]), (10, -3),
                textcoords="offset points", va="center", color="#075560")
    ax.annotate("0.044", (steps[-1], loss[-1]), (-9, 12),
                textcoords="offset points", ha="right", color="#075560")
    ax.set(title="Entry Level: ACT V2 training loss",
           xlabel="Optimizer step", ylabel="Training loss (log scale)",
           xlim=(-1200, 70000), ylim=(0.034, 18))
    ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000, 60000, 68000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:g}k"))
    ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 10], labels=["0.05", "0.1", "0.3", "1", "3", "10"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major", alpha=0.24)
    fig.savefig("entry_act_v2_training_loss.png", dpi=300, facecolor="white")

if __name__ == "__main__":
    data = load_log(sys.argv[1])
    print(f"{len(data)} logged points: {data[0]} to {data[-1]}")
    draw(data)
