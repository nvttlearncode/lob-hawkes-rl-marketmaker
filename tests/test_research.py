import numpy as np
import pytest

from lab.hawkes import fit, rescale, simulate
from lab.market import CAP, REGIMES, VPIN, episode, tape
from lab.ppo import Policy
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
    rng = np.random.default_rng(0)
    policy = Policy()
    before = policy.params[4].copy()
    batch = [
        episode(tape(regime, i, 25), policy, rng) for i, regime in enumerate(REGIMES)
    ]
    logs = policy.update(batch, budget=-1000)
    assert logs["dual"] > 0 and np.isfinite(logs["tail"])
    assert not np.array_equal(before, policy.params[4])
    assert all(np.isfinite(p).all() for p in policy.params)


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
