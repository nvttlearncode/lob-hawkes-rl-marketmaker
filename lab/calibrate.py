import json

import numpy as np
from matplotlib import pyplot as plt

from .hawkes import fit, model, rescale, simulate


def run():
    mu, K, beta = model()
    train = simulate(mu, K, beta, 3000, np.random.default_rng(123))
    test = simulate(mu, K, beta, 500, np.random.default_rng(456))
    m, A = fit(train, 6, beta, 3000)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    checks = []
    for name, ax, (x, ks) in zip(
        [
            "Limit bid",
            "Limit ask",
            "Market buy",
            "Market sell",
            "Cancel bid",
            "Cancel ask",
        ],
        axes.flat,
        rescale(test, m, A, beta),
    ):
        q = -np.log1p(-(np.arange(len(x)) + 0.5) / len(x))
        ax.scatter(q, np.sort(x), s=6, color="#007e83")
        ax.plot(q, q, "--", color="#d15c2d")
        ax.set_title(f"{name} · KS p={ks.pvalue:.3f}")
        checks.append({"channel": name, "n": len(x), "D": ks.statistic, "p": ks.pvalue})
    fig.supxlabel("Exponential quantile")
    fig.supylabel("Held-out integrated intensity")
    fig.savefig("reports/figures/qq.png", dpi=240)
    with open("reports/calibration.json", "w") as f:
        json.dump(
            {
                "train": len(train),
                "test": len(test),
                "mu": m.tolist(),
                "K": A.tolist(),
                "beta": beta.tolist(),
                "rho": max(abs(np.linalg.eigvals(A.sum(2)))),
                "mae": np.abs(A - K).mean(),
                "checks": checks,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    run()
