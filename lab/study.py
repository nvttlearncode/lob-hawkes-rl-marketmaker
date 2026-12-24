import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon

from .market import REGIMES, episode, tape
from .ppo import SEEDS, Policy, collect

OUT = Path("reports")
N = 200
FIRST = 30000
DELAYS = (0, 5, 20, 50)
NAMES = ("AS", "GLT", "OBI", "PPO", "Safe-PPO")
RESAMPLES = 2000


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


def evaluate():
    torch.set_num_threads(1)
    models = {(name, s): Policy.load(name, s) for name in NAMES[3:] for s in SEEDS}
    seeds = range(FIRST, FIRST + N)
    uniforms = np.array([np.random.default_rng(i + 1000000).random(120) for i in seeds])
    samples = {}
    rows = []
    for regime in REGIMES:
        paths = [tape(regime, i) for i in seeds]
        samples[regime] = {}
        for ms in DELAYS:
            sample = samples[regime][ms] = {}
            for name in NAMES:
                for s in SEEDS if name in NAMES[3:] else (0,):
                    if s:
                        traces, _, _ = collect(models[name, s], paths, uniforms, ms)
                    else:
                        traces = [episode(path, name, latency=ms)[0] for path in paths]
                    if s in (0, SEEDS[0]):
                        sample[name] = traces[0].tolist()
                    for i, trace in zip(seeds, traces):
                        rows.append(
                            dict(
                                regime=regime,
                                latency=ms,
                                policy=name,
                                train=s,
                                seed=i,
                                **metrics(trace),
                            )
                        )
            print(regime, ms, flush=True)
    with open(OUT / "episodes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "paths.json").write_text(json.dumps(samples, separators=(",", ":")))


def interval(point, draws):
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(point), "low": float(lo), "high": float(hi)}


def summarize():
    """Crossed bootstrap. Each replicate shares tape and training indices across cells."""
    with open(OUT / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    keys = list(rows[0])[5:]
    cells = {}
    for row in rows:
        key = (row["regime"], int(row["latency"]), row["policy"])
        cells.setdefault(key, []).append([float(row[m]) for m in keys])
    rng = np.random.default_rng(756)
    train = rng.integers(len(SEEDS), size=(RESAMPLES, len(SEEDS)))
    evaluation = rng.integers(N, size=(RESAMPLES, N))
    summary = {}
    paired = {}
    for regime in (*REGIMES, "Pooled"):
        summary[regime] = {}
        paired[regime] = {}
        for ms in DELAYS:
            group = summary[regime][ms] = {}
            contrasts = paired[regime][ms] = {}
            pnl = {}
            tails = {}
            for name in NAMES:
                regimes = REGIMES if regime == "Pooled" else (regime,)
                arrays = [
                    np.array(cells[r, ms, name]).reshape(-1, N, len(keys))
                    for r in regimes
                ]
                values = np.stack(arrays, axis=2)
                ntrain = values.shape[0]
                indices = train if ntrain > 1 else np.zeros((RESAMPLES, 1), dtype=int)
                estimates = group[name] = {}
                # Keep regimes together when resampling a tape seed.
                for j, k in enumerate(keys):
                    data = values[..., j]
                    average = data.mean(axis=2)
                    draws = np.nanmean(
                        average[indices[:, :, None], evaluation[:, None, :]],
                        axis=(1, 2),
                    )
                    estimates[k] = interval(np.nanmean(average), draws)
                    if k == "pnl":
                        pnl[name] = (average, draws)
                # Both tail masses are integral for the chosen evaluation size.
                losses = -values[..., 0]
                sample = losses[indices[:, :, None], evaluation[:, None, :]].reshape(
                    RESAMPLES, indices.shape[1], -1
                )
                for level in (95, 99):
                    count = round(sample.shape[-1] * (100 - level) / 100)
                    tail = np.partition(sample, -count, axis=-1)[:, :, -count:].mean(
                        axis=(1, 2)
                    )
                    point = np.mean([cvar(v.flatten(), level / 100) for v in losses])
                    estimates[f"cvar{level}"] = interval(point, tail)
                    if level == 95:
                        tails[name] = (point, tail)
            for other in ("AS", "PPO"):
                a, boot = pnl["Safe-PPO"]
                b, control = pnl[other]
                diff = (a - b).mean(0)
                contrasts[other] = {
                    **interval(diff.mean(), boot - control),
                    "delta_tail": interval(
                        tails["Safe-PPO"][0] - tails[other][0],
                        tails["Safe-PPO"][1] - tails[other][1],
                    ),
                    "p": float(wilcoxon(diff).pvalue) if diff.any() else 1.0,
                }
    for name, data in [("summary", summary), ("paired", paired)]:
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    evaluate()
    summarize()
