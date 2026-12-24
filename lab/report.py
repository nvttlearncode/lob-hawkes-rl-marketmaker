"""Render the offline replay and research note from the saved experiment."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from plotly.offline import get_plotlyjs

from .study import OUT, cvar


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def figure(stats):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    palette = ["#284665", "#6589aa", "#b4b7bc", "#009787", "#d76533"]
    for ax, key, title in zip(
        axes,
        ["pnl", "cvar95"],
        ["Mean terminal P&L · higher is better", "95% loss CVaR · lower is better"],
    ):
        for i, (name, color) in enumerate(zip(stats["Normal"], palette)):
            ax.bar(
                np.arange(len(stats)) + 0.16 * (i - 2),
                [v[name][key] for v in stats.values()],
                0.15,
                label=name,
                color=color,
            )
        ax.set_xticks(range(len(stats)), stats, rotation=15)
        ax.axhline(0, color="#465460", lw=0.7)
        ax.set_ylabel("Ticks")
        ax.set_title(title, pad=16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncols=3, loc="lower left", fontsize=8)
    fig.savefig(OUT / "figures/stress.png", dpi=240)


def render():
    stats = load("summary")
    figure(stats)
    template = Path("dashboard/template.html").read_text()
    html = template.replace("/*DATA*/", json.dumps(load("paths"))).replace(
        "/*PLOTLY*/", get_plotlyjs()
    )
    Path("dashboard/index.html").write_text(html)
    bench = load("benchmark")
    cpp = bench["Book"]["median"]
    ref = bench["Reference"]["median"]
    cal = load("calibration")
    diagnostics = "\n".join(
        f"|{r['channel']}|{r['n']}|{r['D']:.4f}|{r['p']:.4f}|" for r in cal["checks"]
    )
    metrics = [
        "pnl",
        "sharpe",
        "sortino",
        "drawdown",
        "cvar95",
        "cvar99",
        "inventory",
        "fill",
        "adverse",
    ]
    table = []
    for regime, group in stats.items():
        for name, values in group.items():
            cells = "|".join(f"{values[k]:.3f}" for k in metrics)
            table.append(f"|{regime}|{name}|{cells}|")
    paired = []
    for regime, comparisons in load("paired").items():
        for other, r in comparisons.items():
            delta = stats[regime]["Safe"]["cvar95"] - stats[regime][other]["cvar95"]
            paired.append(
                f"|{regime}|{other}|{r['delta']:.2f}|[{r['low']:.2f}, {r['high']:.2f}]|{r['wins']}|{r['p']:.3g}|{delta:.2f}|"
            )
    with open(OUT / "episodes.csv") as f:
        losses = [-float(r["pnl"]) for r in csv.DictReader(f) if r["policy"] == "Safe"]
    tokens = {
        "STRESS": "\n".join(table),
        "PAIRED": "\n".join(paired),
        "DIAGNOSTICS": diagnostics,
        "BENCH": f"{cpp:,.0f} native versus {ref:,.0f} reference events/s ({cpp / ref:.2f}×)",
        "FIT": f"{cal['train']:,} training and {cal['test']:,} validation arrivals. The fitted spectral radius is {cal['rho']:.3f} and mean absolute component error in K is {cal['mae']:.4f}",
        "TAIL": f"{cvar(np.array(losses), 0.95):.2f}",
    }
    paper = Path("lab/paper.md.in").read_text()
    for k, v in tokens.items():
        paper = paper.replace("@" + k + "@", v)
    Path("PAPER.md").write_text(paper)


if __name__ == "__main__":
    render()
