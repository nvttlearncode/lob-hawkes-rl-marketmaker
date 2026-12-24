"""CPU PPO with independent reward and excess-loss baselines."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .market import ACTIONS, REGIMES, exchange, shaped_rewards, tape

SEEDS = (17, 43, 89)
OUT = Path("reports")
BATCH = 64
UPDATES = 40
BUDGET = 35.0
ALPHA = 0.95


@dataclass
class PID:
    integral: float = 0.0
    previous: float = 0.0
    dual: float = 0.0

    def step(self, tail, budget=BUDGET):
        error = (tail - budget) / 100
        self.integral = float(np.clip(self.integral + 0.03 * error, 0, 2))
        derivative = error - self.previous
        self.previous = error
        self.dual = float(
            np.clip(0.08 * error + self.integral + 0.01 * derivative, 0, 2)
        )
        return self.dual


def gae(rewards, values, lam=0.95):
    """Finite horizon, gamma=1. No bootstrap across episode boundaries."""
    delta = rewards - values
    delta[:, :-1] += values[:, 1:]
    for t in range(delta.shape[1] - 2, -1, -1):
        delta[:, t] += lam * delta[:, t + 1]
    return delta


def network(outputs):
    return nn.Sequential(
        nn.Linear(6, 128),
        nn.Tanh(),
        nn.Linear(128, 64),
        nn.Tanh(),
        nn.Linear(64, outputs),
    )


class Policy(nn.Module):
    def __init__(self, seed=17):
        super().__init__()
        torch.manual_seed(seed)
        self.actor = network(len(ACTIONS))
        self.reward_value = network(1)
        self.tail_value = network(1)
        self.pid = PID()

    @torch.no_grad()
    def choose(self, state, rng):
        x = torch.as_tensor(state, dtype=torch.float32)
        p = self.actor(x).softmax(-1).numpy().astype(float)
        p /= p.sum()
        a = p.argmax() if rng is None else rng.choice(len(p), p=p)
        return a, p[a], self.reward_value(x).item() * 100

    @classmethod
    def load(cls, name, seed):
        policy = cls(seed)
        policy.load_state_dict(
            torch.load(OUT / f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
        )
        return policy.eval()


@torch.no_grad()
def collect(policy, paths, uniforms, latency=0):
    """Batch actor inference while each tape keeps a separate native order book."""
    sims = [exchange(path, latency) for path in paths]
    batch, steps = uniforms.shape
    states = np.empty((batch, steps, 6), dtype=np.float32)
    actions = np.empty((batch, steps), dtype=np.int64)
    traces = np.empty((batch, steps, 8), dtype=np.int64)
    states[:, 0] = [next(sim) for sim in sims]
    for t in range(steps):
        prob = policy.actor(torch.from_numpy(states[:, t])).softmax(-1).numpy()
        actions[:, t] = (uniforms[:, t, None] > prob.cumsum(1)[:, :-1]).sum(1)
        for j, sim in enumerate(sims):
            try:
                states[j, t + 1] = sim.send(ACTIONS[actions[j, t]])
            except StopIteration as end:
                if t != steps - 1:
                    raise ValueError("unequal tape lengths") from end
                traces[j] = end.value
    return traces, torch.from_numpy(states), torch.from_numpy(actions)


def update(policy, optimizer, batch, constrained):
    traces, x, actions = batch
    loss = -traces[:, -1, 4]
    quantile = np.quantile(loss, ALPHA, method="inverted_cdf")
    excess = np.maximum(loss - quantile, 0) / (1 - ALPHA)
    tail = quantile + excess.mean()
    dual = policy.pid.step(tail) if constrained else 0.0
    rewards = torch.tensor(shaped_rewards(traces, x.numpy()), dtype=torch.float32)
    with torch.no_grad():
        value = policy.reward_value(x).squeeze(-1) * 100
        reward_adv = gae(rewards, value)
        value_target = (value + reward_adv) / 100
        risk_target = torch.tensor(excess, dtype=torch.float32)[:, None].expand_as(
            value
        )
        risk_adv = risk_target - policy.tail_value(x).squeeze(-1) * 1000
        # Common fixed unit, no minibatch standardization or mixing of critic targets.
        advantage = (reward_adv - dual * risk_adv) / 50
        old_log = (
            policy.actor(x).log_softmax(-1).gather(-1, actions[..., None]).squeeze(-1)
        )
    x = x.flatten(0, 1)
    for _ in range(4):
        for ix in torch.randperm(len(x)).split(1024):
            sample = x[ix]
            dist = torch.distributions.Categorical(logits=policy.actor(sample))
            ratio = (dist.log_prob(actions.flatten()[ix]) - old_log.flatten()[ix]).exp()
            a = advantage.flatten()[ix]
            surrogate = torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
            actor = -surrogate.mean() - 0.01 * dist.entropy().mean()
            reward_error = (
                policy.reward_value(sample).flatten() - value_target.flatten()[ix]
            )
            tail_error = (
                policy.tail_value(sample).flatten() - risk_target.flatten()[ix] / 1000
            )
            objective = (
                actor + 0.5 * (reward_error.square() + tail_error.square()).mean()
            )
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            for module in (policy.actor, policy.reward_value, policy.tail_value):
                nn.utils.clip_grad_norm_(
                    module.parameters(), 0.5, error_if_nonfinite=True
                )
            optimizer.step()
    return {"mean": float(-loss.mean()), "tail": float(tail), "dual": dual}


def train_pair(seed):
    models = {name: Policy(seed) for name in ("PPO", "Safe-PPO")}
    optimizers = {
        name: torch.optim.Adam(model.parameters(), lr=0.0004)
        for name, model in models.items()
    }
    rng = np.random.default_rng(seed)
    history = {name: [] for name in models}
    for epoch in range(UPDATES):
        paths = [
            tape(REGIMES[j % 4], seed * 10000 + epoch * BATCH + j) for j in range(BATCH)
        ]
        uniforms = rng.random((BATCH, len(paths[0])))
        for name, model in models.items():
            torch.manual_seed(seed * 10000 + epoch)
            batch = collect(model, paths, uniforms)
            logs = update(model, optimizers[name], batch, name == "Safe-PPO")
            history[name].append(logs)
        print(seed, epoch + 1, logs, flush=True)
    for name, model in models.items():
        torch.save(model.state_dict(), OUT / f"{name}-{seed}.pt")
    return history


if __name__ == "__main__":
    torch.set_num_threads(1)
    histories = {seed: train_pair(seed) for seed in SEEDS}
    (OUT / "training.json").write_text(json.dumps(histories, indent=2))
