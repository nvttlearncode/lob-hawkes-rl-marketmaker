"""Paired exogenous event tapes. Prices, cash and wealth use integer ticks."""

from collections import deque
from functools import lru_cache
from math import log1p

import numpy as np
from scipy.linalg import expm

from .engine import Gateway
from .hawkes import model, simulate

REGIMES = ("Normal", "High volatility", "Toxic flow", "Flash crash")
CAP = 6
GAMMA = 0.12
KAPPA = 0.8
ACTIONS = ((1, 1), (2, 2), (1, 3), (3, 1), (2, 4), (4, 2), (0, 0))


def tape(regime, seed, steps=120):
    rng = np.random.default_rng(seed)
    mu, K, beta = model()
    if regime == "Toxic flow":
        K[2, 2, 0] += 0.32
        K[3, 3, 0] += 0.32
    if regime not in REGIMES:
        raise ValueError(regime)
    events = simulate(mu, K, beta, steps * 0.5, rng)
    blocks = [[] for _ in range(steps)]
    for t, j in events:
        blocks[int(t * 2)].append(
            (float(t * 1000 % 500), int(j), int(rng.integers(1, 5)))
        )
    path = []
    for i, orders in enumerate(blocks):
        noise = rng.normal(0, 1.8 if regime == "High volatility" else 0.55)
        if regime == "Flash crash" and 0.45 <= i / steps < 0.52:
            orders.extend([(ms, 3, 5) for ms in (10, 25, 45)])
            orders.sort()
            noise -= 3
        flow = sum(v * (1 if j == 2 else -1) for _, j, v in orders if j in (2, 3))
        move = round(noise + flow * (0.48 if regime == "Toxic flow" else 0.075))
        path.append((orders, move))
    return path


class VPIN:
    """Absolute volume imbalance in a rolling set of equal-volume buckets."""

    def __init__(self):
        self.recent = deque(maxlen=6)
        self.volume = self.net = 0

    def add(self, buy, size):
        while size:
            amount = min(size, 12 - self.volume)
            self.net += amount if buy else -amount
            self.volume += amount
            size -= amount
            if self.volume == 12:
                self.recent.append(abs(self.net) / 12)
                self.volume = self.net = 0

    def value(self):
        return sum(self.recent) / max(1, len(self.recent))


@lru_cache(None)
def glt(time):
    # Backward solution in remaining time with hard reflecting inventory limits.
    q = np.arange(-CAP, CAP + 1)
    eta = (1 + GAMMA / KAPPA) ** (-1 - KAPPA / GAMMA)
    off = np.diag(np.ones(2 * CAP), 1)
    generator = eta * (off + off.T) - np.diag(0.5 * KAPPA * GAMMA * q * q)
    return expm(generator * time) @ np.ones(len(q))


def baseline(name, q, remaining, imbalance):
    time = round(5 * remaining, 3)
    base = log1p(GAMMA / KAPPA) / GAMMA
    if name == "AS":
        half = base + 0.5 * GAMMA * time
        return half + q * GAMMA * time, half - q * GAMMA * time
    if name == "GLT":
        v = glt(time)
        i = q + CAP
        return tuple(
            base + np.log(v[i] / v[i + s]) / KAPPA if 0 <= i + s < len(v) else 0
            for s in (1, -1)
        )
    if name != "OBI":
        raise ValueError(name)
    skew = 0.28 * q - imbalance
    return 1.5 + skew, 1.5 - skew


def exchange(path, latency=0):
    """Yield pre-decision state, receive offsets and return the filled trace.

    Strategy orders expire at the window boundary on the exchange.
    Background requests are already timestamped in exchange time.
    """
    if not 0 <= latency < 500:
        raise ValueError("latency must be in [0, 500) ms")
    gateway = Gateway()
    book = gateway.book
    background = [deque(), deque()]
    mid = 10000
    cash = q = placed = uid = 0
    vpin = VPIN()
    vol = 1.0
    trace = []

    for i, (orders, move) in enumerate(path):
        for side in (True, False):
            if not book.depth(side, 1):
                uid += 1
                book.submit(uid, side, mid + (-2 if side else 2), 3, "limit")
                background[side].append(uid)
        bid, ask = [sum(v for _, v in book.depth(side, 3)) for side in (True, False)]
        imbalance = (bid - ask) / (bid + ask)
        remaining = 1 - i / len(path)
        state = np.array(
            [q / CAP, imbalance, vpin.value(), vol / 3, remaining, abs(q) / CAP]
        )
        offsets = yield state
        makers = {}
        for side, distance in zip((True, False), offsets):
            if (q if side else -q) >= CAP or tuple(offsets) == (0, 0):
                continue
            sign = 1 if side else -1
            uid += 1
            makers[uid] = sign
            price = mid - sign * max(1, round(distance))
            gateway.send(latency, uid, side, price, 1, "limit")
            placed += 1
        fills = cost = 0
        for ms, kind, size in orders:
            # Equal timestamps process the earlier submitted quote first.
            gateway.advance(i * 500 + ms)
            side = kind % 2 == 0
            queue = background[side]
            if kind >= 4:
                while queue and not book.cancel(queue.popleft()):
                    pass
                continue
            uid += 1
            if kind < 2:
                book.submit(uid, side, mid + (-size if side else size), 1, "limit")
                queue.append(uid)
            else:
                vpin.add(side, size)
                for maker, _, price, qty in book.submit(uid, side, 0, size, "market"):
                    if maker in makers:
                        signed = makers[maker] * qty
                        cash -= price * signed
                        q += signed
                        fills += qty
                        cost -= move * signed
        gateway.advance((i + 1) * 500)
        for maker in makers:
            book.cancel(maker)
        if move:
            for queue in background:
                while queue:
                    book.cancel(queue.popleft())
        mid += move
        wealth = cash + q * mid
        vol = 0.85 * vol + 0.15 * abs(move)
        trace.append((mid, bid, ask, q, wealth, fills, cost, placed))
    return np.array(trace)


def episode(path, policy, rng=None, latency=0):
    sim = exchange(path, latency)
    state = next(sim)
    rollout = []
    while True:
        if isinstance(policy, str):
            offsets = baseline(policy, round(state[0] * CAP), state[4], state[1])
        else:
            action, prob, value = policy.choose(state, rng)
            rollout.append((state, action, prob, value))
            offsets = ACTIONS[action]
        try:
            state = sim.send(offsets)
        except StopIteration as end:
            trace = end.value
            break
    if rollout:
        rewards = shaped_rewards(trace, np.array([row[0] for row in rollout]))
        rollout = [(*row, reward) for row, reward in zip(rollout, rewards)]
    return trace, rollout


def shaped_rewards(trace, states):
    wealth = trace[..., 4]
    increments = np.diff(wealth, axis=-1, prepend=0)
    return (
        increments
        - 0.012 * (1 + states[..., 2] + 3 * states[..., 3]) * trace[..., 3] ** 2
    )
