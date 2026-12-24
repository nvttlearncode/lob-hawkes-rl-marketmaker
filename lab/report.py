"""Render all empirical tables and figures from the saved study."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from .market import REGIMES
from .study import DELAYS, NAMES, OUT

COLORS = ["#325775", "#966ab1", "#c28214", "#007e78", "#cf472e"]
LATENCY = {
    "pnl": "Terminal P&L (ticks)",
    "adverse": "Adverse cost (ticks/fill)",
    "fill": "Fill ratio",
}


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def fmt(row):
    return f"{row['mean']:.2f} [{row['low']:.2f}, {row['high']:.2f}]"


def estimates(stats, regime, name, key):
    rows = [stats[regime][str(ms)][name][key] for ms in DELAYS]
    return [np.array([r[field] for r in rows]) for field in ("mean", "low", "high")]


def figures(stats):
    fig, axes = plt.subplots(4, 3, figsize=(14, 12), layout="constrained")
    for row, regime in enumerate(REGIMES):
        for col, (key, title) in enumerate(LATENCY.items()):
            ax = axes[row, col]
            for name, color in zip(NAMES, COLORS):
                point, low, high = estimates(stats, regime, name, key)
                ax.plot(DELAYS, point, "o-", ms=4, label=name, color=color)
                ax.fill_between(DELAYS, low, high, color=color, alpha=0.085)
            ax.set_xticks(DELAYS)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(regime, weight="bold")
            ax.grid(alpha=0.15)
    fig.supxlabel("One-way quote delay (ms)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5
    )
    fig.savefig(OUT / "figures/latency.png", dpi=240)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, key, title in zip(
        axes, ["pnl", "cvar95"], ["Terminal P&L", "95% loss CVaR"]
    ):
        for i, (name, color) in enumerate(zip(NAMES, COLORS)):
            cells = [stats[r]["0"][name][key] for r in REGIMES]
            x = np.arange(4) + 0.15 * (i - 2)
            ax.vlines(
                x, [v["low"] for v in cells], [v["high"] for v in cells], color=color
            )
            ax.scatter(x, [v["mean"] for v in cells], color=color, label=name)
        ax.set_xticks(range(4), REGIMES, rotation=15)
        ax.axhline(0, color="#465460", lw=0.7)
        ax.set_ylabel("Ticks")
        ax.set_title(title + " at zero delay")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.savefig(OUT / "figures/stress.png", dpi=240)
    history = load("training")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key, title in zip(
        axes,
        ["mean", "tail", "dual"],
        ["Batch P&L", "Batch loss CVaR95", "PID multiplier"],
    ):
        for name, color in zip(NAMES[-2:], COLORS[-2:]):
            runs = np.array(
                [[r[key] for r in group[name]] for group in history.values()]
            )
            x = np.arange(1, runs.shape[1] + 1)
            ax.plot(x, runs.T, color=color, alpha=0.23)
            ax.plot(x, runs.mean(0), label=name, color=color)
        ax.set_title(title)
        ax.set_xlabel("Update")
    axes[0].legend()
    fig.savefig(OUT / "figures/training.png", dpi=240)
    plt.close("all")


def dashboard(stats):
    fig = go.Figure()
    buttons = []
    for j, (key, title) in enumerate(LATENCY.items()):
        for name, color in zip(NAMES, COLORS):
            point, low, high = estimates(stats, "Pooled", name, key)
            fig.add_scatter(
                x=DELAYS,
                y=point,
                name=name,
                visible=j == 0,
                line_color=color,
                error_y={
                    "type": "data",
                    "array": high - point,
                    "arrayminus": point - low,
                    "symmetric": False,
                },
            )
        buttons.append(
            {
                "label": title,
                "method": "update",
                "args": [
                    {
                        "visible": [
                            i // len(NAMES) == j
                            for i in range(len(NAMES) * len(LATENCY))
                        ]
                    }
                ],
            }
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#17283b",
        plot_bgcolor="#17283b",
        updatemenus=[
            {
                "buttons": buttons,
                "x": 0,
                "xanchor": "left",
                "y": 1.24,
                "bgcolor": "#284059",
            }
        ],
        legend_orientation="h",
        xaxis={"title": "Delay (ms)", "tickvals": DELAYS},
        margin={"l": 55, "r": 20, "b": 55, "t": 95},
        height=440,
    )
    panel = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        div_id="ablation",
        config={"responsive": True, "displayModeBar": False},
    )
    paths = load("paths")
    # Only cumulative quote count at close is needed for the replay header.
    compact = {
        r: {
            ms: {
                name: [[*row[:6], row[7]] for row in rows]
                for name, rows in group.items()
            }
            for ms, group in delays.items()
        }
        for r, delays in paths.items()
    }
    html = (
        Path("dashboard/template.html")
        .read_text()
        .replace("/*LATENCY*/", panel)
        .replace("/*DATA*/", json.dumps(compact, separators=(",", ":")))
    )
    if len(html.encode()) >= 300000:
        raise ValueError("dashboard exceeds size budget")
    Path("dashboard/index.html").write_text(html)


def render():
    stats = load("summary")
    figures(stats)
    dashboard(stats)
    bench = load("benchmark")
    cpp = bench["Book"]["median"]
    ref = bench["Reference"]["median"]
    cal = load("calibration")
    diagnostics = "\n".join(
        f"|{r['channel']}|{r['n']}|{r['D']:.4f}|{r['p']:.4f}|" for r in cal["checks"]
    )
    table = []
    secondary = []
    for regime in (*REGIMES, "Pooled"):
        for name, values in stats[regime]["0"].items():
            cells = "|".join(
                fmt(values[k]) for k in ("pnl", "cvar95", "cvar99", "drawdown")
            )
            table.append(f"|{regime}|{name}|{cells}|")
            cells = "|".join(
                fmt(values[k])
                for k in ("sharpe", "sortino", "inventory", "fill", "adverse")
            )
            secondary.append(f"|{regime}|{name}|{cells}|")
    paired = []
    for regime, delays in load("paired").items():
        for other, r in delays["0"].items():
            paired.append(
                f"|{regime}|{other}|{fmt(r)}|{fmt(r['delta_tail'])}|{r['p']:.3g}|"
            )
    latency = []
    for name in NAMES:
        for ms, group in stats["Pooled"].items():
            cells = "|".join(fmt(group[name][k]) for k in LATENCY)
            latency.append(f"|{name}|{ms}|{cells}|")
    tokens = {
        "STRESS": "\n".join(table),
        "SECONDARY": "\n".join(secondary),
        "LATENCY": "\n".join(latency),
        "PAIRED": "\n".join(paired),
        "DIAGNOSTICS": diagnostics,
        "BENCH": f"{cpp:,.0f} native versus {ref:,.0f} reference events/s ({cpp / ref:.2f}×)",
        "FIT": f"{cal['train']:,} training and {cal['test']:,} validation arrivals. The fitted spectral radius is {cal['rho']:.3f} and mean absolute component error in K is {cal['mae']:.4f}",
        "TAIL": fmt(stats["Pooled"]["0"]["Safe-PPO"]["cvar95"]),
        "CONTROL": fmt(stats["Pooled"]["0"]["PPO"]["cvar95"]),
    }
    paper = Path("lab/paper.md.in").read_text()
    for k, v in tokens.items():
        paper = paper.replace("@" + k + "@", v)
    Path("PAPER.md").write_text(paper)


if __name__ == "__main__":
    render()
