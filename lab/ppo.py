"""Full-batch clipped PPO with episodic Rockafellar-Uryasev tail penalty."""

import numpy as np

from .market import ACTIONS, REGIMES, episode, tape


class Policy:
    def __init__(self, seed=13):
        rng = np.random.default_rng(seed)
        self.params = [
            rng.normal(0, 0.45, (6, 32)),
            np.zeros(32),
            rng.normal(0, 0.18, (32, 16)),
            np.zeros(16),
            rng.normal(0, 0.05, (16, len(ACTIONS) + 1)),
            np.zeros(len(ACTIONS) + 1),
        ]
        self.first = [np.zeros_like(w) for w in self.params]
        self.second = [np.zeros_like(w) for w in self.params]
        self.iteration = 0
        self.dual = 0.0

    def forward(self, x):
        W, b, U, c, V, d = self.params
        h = np.tanh(x @ W + b)
        z = np.tanh(h @ U + c)
        out = z @ V + d
        logits = out[..., :-1]
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return h, z, p / p.sum(axis=-1, keepdims=True), out[..., -1]

    def choose(self, state, rng):
        _, _, p, v = self.forward(state)
        a = p.argmax() if rng is None else rng.choice(len(p), p=p)
        return a, p[a], v

    def update(self, batch, constrained=True, budget=35):
        # Penalize excess terminal loss once per trajectory in its score gradient.
        losses = np.array([-trace[-1, 4] for trace, _ in batch], dtype=float)
        threshold = np.quantile(losses, 0.95, method="inverted_cdf")
        excess = np.maximum(losses - threshold, 0) / 0.05
        tail = threshold + excess.mean()
        self.dual = max(0, self.dual + 0.002 * (tail - budget)) if constrained else 0.0
        states = []
        actions = []
        old = []
        targets = []
        advantages = []
        for (_, rows), risk in zip(batch, excess):
            x, a, prob, v, reward = map(np.array, zip(*rows))
            returns = reward[::-1].cumsum()[::-1]
            states.extend(x)
            actions.extend(a)
            old.extend(prob)
            targets.extend(returns)
            advantages.extend(returns - v - self.dual * risk)
        x = np.array(states)
        adv = np.array(advantages)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        idx = (np.arange(len(x)), actions)
        for _ in range(5):
            h, z, p, v = self.forward(x)
            ratio = p[idx] / old
            active = np.where(adv > 0, ratio < 1.2, ratio > 0.8)
            grad = -p.copy()
            grad[idx] += 1
            grad *= (-adv * ratio * active)[:, None]
            output = np.column_stack((grad, 0.01 * (v - targets))) / len(x)
            dz = (output @ self.params[4].T) * (1 - z * z)
            dh = (dz @ self.params[2].T) * (1 - h * h)
            self.adam(
                [x.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0), z.T @ output, output.sum(0)]
            )
        return {"mean": -losses.mean(), "tail": tail, "dual": self.dual}

    def adam(self, gradients):
        self.iteration += 1
        for w, m, s, g in zip(self.params, self.first, self.second, gradients):
            m[:] = 0.9 * m + 0.1 * g
            s[:] = 0.999 * s + 0.001 * g * g
            w -= (
                0.004
                * (m / (1 - 0.9**self.iteration))
                / (np.sqrt(s / (1 - 0.999**self.iteration)) + 1e-8)
            )


def train(constrained, epochs=18, batch_size=40):
    policy = Policy()
    rng = np.random.default_rng(42)
    history = []
    for epoch in range(epochs):
        batch = [
            episode(tape(REGIMES[i % 4], epoch * batch_size + i), policy, rng)
            for i in range(batch_size)
        ]
        history.append(policy.update(batch, constrained))
    return policy, history
