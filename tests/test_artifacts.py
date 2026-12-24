"""Verify serialized checkpoints, paired design, metrics and dashboard."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from lab.market import REGIMES, episode, tape
from lab.ppo import BATCH, SEEDS, UPDATES, Policy, collect
from lab.study import DELAYS, FIRST, NAMES, OUT, N, cvar


def test_replay_sample():
    torch.set_num_threads(1)
    paths = json.loads((OUT / "paths.json").read_text())
    policies = {name: Policy.load(name, SEEDS[0]) for name in NAMES[3:]}
    uniforms = np.random.default_rng(FIRST + 1000000).random((1, 120))
    for regime, delays in paths.items():
        path = tape(regime, FIRST)
        for ms, models in delays.items():
            for name, expected in models.items():
                if name in policies:
                    trace = collect(policies[name], [path], uniforms, int(ms))[0][0]
                else:
                    trace = episode(path, name, latency=int(ms))[0]
                np.testing.assert_array_equal(trace, expected)


def test_dashboard():
    html = Path("dashboard/index.html").read_text()
    assert "https://cdn.plot.ly/" in html and len(html.encode()) < 300000
    data = json.loads(html.split("const tapes=")[1].split(";")[0])
    for r, delays in json.loads((OUT / "paths.json").read_text()).items():
        for ms, group in delays.items():
            for name, rows in group.items():
                assert data[r][ms][name] == [[*row[:6], row[7]] for row in rows]


def test_summary():
    groups = {}
    with open(OUT / "episodes.csv") as f:
        for r in csv.DictReader(f):
            key = (r["regime"], int(r["latency"]), r["policy"], int(r["train"]))
            group = groups.setdefault(key, {})
            seed = int(r["seed"])
            assert seed not in group
            group[seed] = float(r["pnl"])
    stats = json.loads((OUT / "summary.json").read_text())
    for regime in REGIMES:
        for ms in DELAYS:
            for name in NAMES:
                values = []
                for s in SEEDS if name in NAMES[3:] else (0,):
                    group = groups.pop((regime, ms, name, s))
                    assert set(group) == set(range(FIRST, FIRST + N))
                    values.append(np.array(list(group.values())))
                cell = stats[regime][str(ms)][name]
                np.testing.assert_allclose(cell["pnl"]["mean"], np.mean(values))
                for level in (95, 99):
                    np.testing.assert_allclose(
                        cell[f"cvar{level}"]["mean"],
                        np.mean([cvar(-v, level / 100) for v in values]),
                    )
    assert not groups


def test_training_design():
    history = json.loads((OUT / "training.json").read_text())
    assert len(SEEDS) >= 3 and UPDATES * BATCH >= 2500
    for seed in SEEDS:
        assert not set(
            range(seed * 10000, seed * 10000 + UPDATES * BATCH)
        ).intersection(range(FIRST, FIRST + N))
        for name in NAMES[3:]:
            logs = history[str(seed)][name]
            assert len(logs) == UPDATES
            assert any(row["dual"] > 0 for row in logs) == (name == "Safe-PPO")
