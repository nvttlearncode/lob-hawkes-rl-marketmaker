import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from .market import REGIMES, episode, tape
from .ppo import train

OUT = Path("reports")
N = 160


def metrics(trace):
    wealth = np.r_[0, trace[:, 4]]
    changes = np.diff(wealth)
    downside = np.sqrt(np.mean(np.minimum(changes, 0) ** 2))
    fills = trace[:, 5].sum()

    def ratio(sd):
        return changes.mean() * np.sqrt(len(changes)) / sd if sd else np.nan

    return {
        "pnl": wealth[-1],
        "sharpe": ratio(changes.std()),
        "sortino": ratio(downside),
        "drawdown": max(np.maximum.accumulate(wealth) - wealth),
        "inventory": trace[:, 3].var(),
        "fill": fills / max(trace[-1, 7], 1),
        "adverse": trace[:, 6].sum() / fills if fills else np.nan,
    }


def cvar(losses, alpha):
    threshold = np.quantile(losses, alpha, method="inverted_cdf")
    return threshold + np.maximum(losses - threshold, 0).mean() / (1 - alpha)


def run():
    policies = {name: name for name in ["AS", "GLT", "OBI"]}
    training = {}
    for name in ["PPO", "Safe"]:
        policies[name], training[name] = train(name == "Safe")
        np.savez(OUT / f"{name}.npz", *policies[name].params)
    (OUT / "training.json").write_text(json.dumps(training, indent=2))
    rows = []
    samples = {}
    summary = {}
    comparisons = {}
    rng = np.random.default_rng(756)
    for regime in REGIMES:
        samples[regime] = {}
        summary[regime] = {}
        outcomes = {name: [] for name in policies}
        for seed in range(10000, 10000 + N):
            path = tape(regime, seed)
            for name, policy in policies.items():
                trace, _ = episode(path, policy, np.random.default_rng(seed + 100000))
                if seed == 10000:
                    samples[regime][name] = trace.tolist()
                row = metrics(trace)
                rows.append(dict(regime=regime, policy=name, seed=seed, **row))
                outcomes[name].append(row["pnl"])
        for name, pnl in outcomes.items():
            subset = [
                row for row in rows if row["policy"] == name and row["regime"] == regime
            ]
            stats = {k: float(np.nanmean([r[k] for r in subset])) for k in row}
            stats.update(
                cvar95=cvar(-np.array(pnl), 0.95), cvar99=cvar(-np.array(pnl), 0.99)
            )
            summary[regime][name] = stats
        comparisons[regime] = {}
        for other in ["AS", "PPO"]:
            diff = np.subtract(outcomes["Safe"], outcomes[other])
            lo, hi = np.quantile(rng.choice(diff, (5000, N)).mean(1), [0.025, 0.975])
            comparisons[regime][other] = {
                "delta": diff.mean(),
                "low": lo,
                "high": hi,
                "p": wilcoxon(diff).pvalue if diff.any() else 1.0,
                "wins": int((diff > 0).sum()),
            }
        print(regime, comparisons[regime], flush=True)
    with open(OUT / "episodes.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name, data in [
        ("paths", samples),
        ("summary", summary),
        ("paired", comparisons),
    ]:
        (OUT / f"{name}.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    run()
