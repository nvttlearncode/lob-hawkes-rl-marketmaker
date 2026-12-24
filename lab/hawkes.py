"""K[target, source, scale] stores integrated excitation."""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest


def model():
    K = np.full((6, 6, 2), 0.008)
    for j in range(6):
        K[j, j] = [0.12, 0.09]
        K[(j + 2) % 6, j] = [0.05, 0.025]
    return np.array([2.0, 2.0, 1.6, 1.6, 0.7, 0.7]), K, np.array([0.7, 4.0])


def simulate(mu, K, beta, T, rng):
    if (
        np.any(mu <= 0)
        or np.any(K < 0)
        or np.any(beta <= 0)
        or max(abs(np.linalg.eigvals(K.sum(2)))) >= 1
    ):
        raise ValueError("require positive rates and stable nonnegative excitation")
    state = np.zeros_like(K[:, 0, :])
    t = 0.0
    events = []
    while True:
        bound = mu.sum() + state.sum()
        dt = rng.exponential(1 / bound)
        t += dt
        if t > T:
            break
        state *= np.exp(-beta * dt)
        rates = mu + state.sum(1)
        draw = rng.random() * bound
        if draw < rates.sum():
            j = rates.cumsum().searchsorted(draw, side="right")
            events.append((t, j))
            state += K[:, j] * beta
    return np.array(events).reshape(-1, 2)


def features(events, d, beta, T):
    """Predictable exponential histories and exact integrated exposure."""
    state = np.zeros((d, len(beta)))
    X = np.ones((len(events), 1 + state.size))
    exposure = np.zeros_like(state)
    last = 0
    for row, (t, j) in enumerate(events):
        if not last < t <= T or not 0 <= j < d or int(j) != j:
            raise ValueError("invalid event")
        state *= np.exp(-beta * (t - last))
        X[row, 1:] = state.ravel()
        state[int(j)] += beta
        exposure[int(j)] += -np.expm1(-beta * (T - t))
        last = t
    return X, np.r_[T, exposure.ravel()]


def fit(events, d, beta, T):
    X, integral = features(events, d, beta, T)
    params = []
    for j in range(d):
        rows = X[events[:, 1] == j]
        if not len(rows):
            raise ValueError("empty channel")

        def objective(w, rows=rows):
            rate = rows @ w
            return integral @ w - np.log(rate).sum(), integral - rows.T @ (1 / rate)

        start = np.r_[len(rows) / T, np.full(X.shape[1] - 1, 0.01)]
        result = minimize(
            objective,
            start,
            jac=True,
            bounds=[(1e-8, None)] + [(0, None)] * (len(start) - 1),
            method="L-BFGS-B",
            options={"ftol": 1e-12},
        )
        if not result.success:
            raise RuntimeError(result.message)
        params.append(result.x)
    W = np.array(params)
    return W[:, 0], W[:, 1:].reshape(d, d, -1)


def rescale(events, mu, K, beta):
    state = np.zeros_like(K[:, 0, :])
    accumulated = np.zeros_like(mu, dtype=float)
    samples = [[] for _ in mu]
    last = 0
    for t, j in events:
        j = int(j)
        dt = t - last
        decay = np.exp(-beta * dt)
        accumulated += mu * dt + (state * (1 - decay)).sum(1)
        samples[j].append(accumulated[j])
        accumulated[j] = 0
        state = state * decay + K[:, j]
        last = t
    return [(np.array(x), kstest(x, "expon")) for x in samples]
