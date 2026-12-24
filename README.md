# LOB × Hawkes | Market Making Lab v2

[Research paper](PAPER.md) · [Interactive replay](dashboard/index.html) · [Episode data](reports/episodes.csv) · [Build and tests](.github/workflows/ci.yml)

How much protection does a CVaR penalty buy when market orders cluster? This lab connects an order-level C++17 exchange to six interacting Hawkes streams and five market makers. Every policy faces the same exogenous tape for each evaluation seed.

![Mean terminal wealth and loss CVaR by regime](reports/figures/stress.png)

**Experiment design.** PPO and Safe-PPO train on matched tapes for three independent initializations, with 2,560 episodes per policy and initialization. Evaluation crosses 200 new tape seeds with four market regimes and four quote delays. The paper reports crossed bootstrap intervals and paired comparisons.

**Result.** Safe-PPO missed its loss budget and had worse out-of-sample CVaR95 than matched PPO. Later quotes missed some forced selling in the crash, reversing the usual direction of the latency effect. See the [paired estimates](PAPER.md#paired-policy-ablation).

![Latency experiment](reports/figures/latency.png)

## Explore a run

Download or clone the repository and open [dashboard/index.html](dashboard/index.html) locally. Plotly.js loads from the versioned CDN, so opening the dashboard requires internet access. Select a regime, quote delay and policy to inspect the same seed across reference prices, top-three depth, inventory and marked wealth. The [CSV](reports/episodes.csv) contains every evaluation episode.

## Reproduce

Use CPython 3.11 with development headers and a C++17 compiler. From the repository root on Linux or macOS run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python -m pytest -q
python -m lab.benchmark > reports/benchmark.json
python -m lab.calibrate
python -m lab.ppo
python -m lab.study
python -m lab.report
python -m pytest -q
```

The experiment overwrites the saved checkpoints and measurements. The report renderer fills numerical tables and graphics from disk. Review the interpretation in [the manuscript template](lab/paper.md.in) after changing the model. Timings vary by CPU and build flags.

For an isolated test run use

```sh
docker build -t lob-lab .
docker run --rm lob-lab
```

## Submit an order

```python
from lab.engine import Gateway

exchange = Gateway()
exchange.send(2, 41, False, 101, 3, "limit")
exchange.send(3, 42, True, 101, 2, "fok")
assert exchange.advance(3) == [[], [(41, 42, 101, 2)]]
exchange.send(1, 41)  # cancel the remaining lot
assert exchange.advance(4) == [True]
```

Each message uses a delay relative to the current clock. Submission arguments are ID, buy flag, integer tick price, positive lot count and one of `limit`, `market`, `ioc`, `fok`. Market orders ignore price. Trades contain maker ID, taker ID, resting price and lots. IDs must be unique among live orders. Use `book.ahead(id)` for lots ahead at the same price and `book.depth(buy, n)` for the best n levels. The exchange is single-threaded.

## Research map

|Component|Implementation|Evidence|
|---|---|---|
|Price-time priority and message latency|[C++ book](lab/book.cpp), [gateway and Python oracle](lab/engine.py)|[Timing samples](reports/benchmark.json), [Hypothesis comparisons](tests/test_engine.py)|
|Ogata thinning and fixed-decay MLE|[Hawkes](lab/hawkes.py)|[Parameters and KS tests](reports/calibration.json), [QQ plots](reports/figures/qq.png)|
|AS, GLT, imbalance and execution|[Market](lab/market.py)|[Sample paths](reports/paths.json)|
|Neural actor-critic and CVaR dual update|[PyTorch PPO](lab/ppo.py)|[Training history](reports/training.json)|
|Matched scenarios and inference|[Study](lab/study.py)|[Summary](reports/summary.json), [paired tests](reports/paired.json)|

Synthetic ticks have no currency conversion. All reported P&L uses a marked terminal position, zero fees and simulated one-way entry delays of 0, 5, 20 and 50 ms. See [limitations](PAPER.md#6-scope) before extrapolating.

MIT licensed. Plotly.js is loaded from its CDN under the MIT license.
