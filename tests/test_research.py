import numpy as np
import pytest
import torch

from lab.hawkes import fit, rescale, simulate
from lab.market import CAP, REGIMES, VPIN, episode, tape
from lab.ppo import PID, Policy, collect, gae, update
from lab.study import cvar


def test_mle_recovery():
    mu = np.array([0.7, 0.9])
    K = np.array([[[0.27], [0.12]], [[0.08], [0.33]]])
    beta = np.array([1.5])
    data = simulate(mu, K, beta, 5000, np.random.default_rng(31))
    m, A = fit(data, 2, beta, 5000)
    np.testing.assert_allclose(mu, m, atol=0.06)
    np.testing.assert_allclose(K, A, atol=0.045)
    with pytest.raises(ValueError):
        simulate(mu, K * 4, beta, 1, None)


def test_integral():
    events = np.array([[1.0, 0], [2.0, 1], [3.0, 0]])
    x = rescale(events, np.ones(2), np.ones((2, 2, 1)) * 0.1, np.array([2.0]))
    assert x[0][0][1] == pytest.approx(2 + 0.1 * (2 - np.exp(-4) - np.exp(-2)))


def test_training():
    torch.set_num_threads(1)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters())
    params = [
        next(net.parameters())
        for net in (policy.actor, policy.reward_value, policy.tail_value)
    ]
    before = [p.detach().clone() for p in params]
    paths = [tape(r, i, 25) for i, r in enumerate(REGIMES)]
    batch = collect(policy, paths, np.random.default_rng(42).random((4, 25)))
    batch[0][0, -1, 4] = -1000
    logs = update(policy, opt, batch, True)
    assert logs["dual"] > 0 and np.isfinite(logs["tail"])
    assert all(
        torch.isfinite(p).all() and not torch.equal(p, b)
        for p, b in zip(params, before)
    )


def test_pid():
    pid = PID()
    assert pid.step(135) == pytest.approx(0.12)
    assert pid.step(135) == pytest.approx(0.14)
    assert pid.step(-500) == 0
    assert pid.step(1e6) == 2 and pid.integral == 2
    assert pid.step(-1e6) == 0 and pid.integral == 0


def test_gae_terminal():
    rewards = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
    values = torch.tensor([[2.0, 1.0], [0.0, 0.0]])
    torch.testing.assert_close(
        gae(rewards, values), torch.tensor([[0.95, 1.0], [0.0, 0.0]])
    )


@pytest.mark.parametrize("ms,fills", [(0, 1), (5, 1), (20, 0), (50, 0)])
def test_latency_interleaves_quotes_and_flow(ms, fills):
    trace, _ = episode([([(5.0, 2, 4)], 0)], "AS", latency=ms)
    assert trace[0, 5] == fills


@pytest.mark.parametrize("name", ["AS", "GLT", "OBI", Policy()])
def test_risk_limits(name):
    trace, _ = episode(tape("Flash crash", 12), name)
    assert abs(trace[:, 3]).max() <= CAP
    assert trace[:, 5].sum() <= trace[-1, 7]


def test_tail_and_buckets():
    assert cvar(np.arange(10), 0.85) == pytest.approx((9 + 0.5 * 8) / 1.5)
    v = VPIN()
    v.add(True, 18)
    v.add(False, 6)
    assert v.value() == 0.5
