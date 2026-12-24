"""Verify the published sample, checkpoints and table inputs together."""

import csv
import json
from pathlib import Path

import numpy as np

from lab.market import episode, tape
from lab.ppo import Policy
from lab.study import OUT, N, cvar


def test_replay_sample():
    paths = json.loads((OUT / "paths.json").read_text())
    for regime, models in paths.items():
        path = tape(regime, 10000)
        for name, expected in models.items():
            policy = name
            if name in ("Safe", "PPO"):
                policy = Policy()
                with np.load(OUT / f"{name}.npz") as checkpoint:
                    policy.params = list(checkpoint.values())
            trace, _ = episode(path, policy, np.random.default_rng(110000))
            np.testing.assert_array_equal(trace, expected)
    assert json.dumps(paths) in Path("dashboard/index.html").read_text()


def test_summary():
    with open(OUT / "episodes.csv") as f:
        data = list(csv.DictReader(f))
    stats = json.loads((OUT / "summary.json").read_text())
    for regime, models in stats.items():
        for name, summary in models.items():
            rows = [r for r in data if r["regime"] == regime and r["policy"] == name]
            assert len({r["seed"] for r in rows}) == len(rows) == N
            losses = -np.array([float(r["pnl"]) for r in rows])
            for metric, value in summary.items():
                if metric.startswith("cvar"):
                    calculated = cvar(losses, int(metric[-2:]) / 100)
                else:
                    calculated = np.nanmean([float(r[metric]) for r in rows])
                np.testing.assert_allclose(value, calculated)
