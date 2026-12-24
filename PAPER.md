# When does a tail penalty protect a liquidity provider?

**A paired simulation study of queue priority, clustered flow and inventory risk**

## Abstract

We compare a constrained neural market maker with three analytical rules and an otherwise identical policy without a tail penalty. The experiment uses six interacting order streams and integer-price execution. Safe PPO earns more on average than Avellaneda–Stoikov in this simulation, yet its advantage becomes uncertain in a crash. The loss budget fails out of sample. A higher mean can coexist with larger losses during sustained directional trading.

## 1. Exchange and identification

The question is whether optimizing a terminal tail objective improves realized protection at a fixed position limit. Each strategy sees the same exogenous order requests for a given regime and seed. Its own queue priority changes subsequent executions. We replay separate C++ books to prevent interference between strategies. Each price level holds an arrival-ordered list. An ID index points to live nodes. Marketable orders execute at resting prices and FOK checks eligible volume before mutating any level. A Python arrival heap permits message-specific delays. We set latency to zero in this experiment.

A warmed five-run median on 300,000 prebuilt Python messages gives **3,385,112 native versus 957,316 reference events/s (3.54×)**. Each six-message cycle submits three limits, sweeps two bids with a market order, partially consumes an ask via IOC and cancels the balance. Timing includes Python dispatch and trade conversion. It excludes tape construction and the gateway. This shallow-book rate depends on workload and hardware. [Raw timings](reports/benchmark.json)

## 2. Arrival process and calibration

Channels are bid limit, ask limit, market buy, market sell, bid cancel and ask cancel. For target $i$, source $j$ and scale $r$ we define

$$
\lambda_i(t)=\mu_i+\sum_{j,r}K_{ijr}\sum_{s\in N_j,\ s<t}\beta_r e^{-\beta_r(t-s)}.
$$

The integrated branching matrix is $\sum_r K_r$. Its spectral radius must be below one for simulation. Between arrivals the current total intensity bounds its future value. Ogata thinning samples a proposal at that bound and allocates one uniform draw across the decayed channel intensities and the rejection interval.

We fix $\beta=(0.7,4)$ and minimize the negative log likelihood by channel with nonnegative L-BFGS-B bounds and an analytic gradient. The right boundary enters exactly through

$$
\ell_i=\sum_{t\in N_i}\log\lambda_i(t)-T\mu_i-\sum_{j,r}K_{ijr}\sum_{s\in N_j}(1-e^{-\beta_r(T-s)}).
$$

Independent empty-history paths of 3,000 and 500 seconds (seeds 123 and 456) yield 39,850 training and 6,627 validation arrivals. The fitted spectral radius is 0.391 and mean absolute component error in K is 0.0150. The optimizer does not impose stationarity. We check it separately. Simulation experiments below use the known generating parameters to isolate policy errors.

Consecutive same-channel compensator increments should follow Exp(1). We integrate through all intervening events and apply a one-sample KS diagnostic on the validation path. Estimated parameters and cross-channel dependence limit interpretation of nominal p-values.

|Channel|Events|KS D|p|
|---|---:|---:|---:|
|Limit bid|1427|0.0171|0.7896|
|Limit ask|1416|0.0157|0.8703|
|Market buy|1261|0.0153|0.9255|
|Market sell|1231|0.0272|0.3163|
|Cancel bid|656|0.0252|0.7905|
|Cancel ask|636|0.0359|0.3758|

![Exponential rescaling diagnostics](reports/figures/qq.png)

## 3. Quotes and risk objective

All rules quote one lot per enabled side, rounded to at least one tick away from the external reference price $S$. A hard limit blocks increases beyond six lots in either direction. Let $\gamma=0.12$, $k=0.8$, $\sigma=A=1$, $b=\log(1+\gamma/k)/\gamma$ and $\tau$ be five times the fraction of the episode left.

* **AS** uses the Avellaneda–Stoikov reservation price $S-q\gamma\sigma^2\tau$ and half spread $b+\gamma\sigma^2\tau/2$.
* **GLT** uses the finite-inventory Guéant–Lehalle–Tapia solution $v=\exp(M\tau)\mathbf 1$. The diagonal is $-k\gamma\sigma^2 q^2/2$ and adjacent entries are $A(1+\gamma/k)^{-1-k/\gamma}$. Bid and ask offsets are $b+k^{-1}\log(v_q/v_{q\pm1})$ respectively.
* **OBI** skews a 1.5 tick half spread by $0.28q-(B-D)/(B+D)$ where $B,D$ are volumes at the top three bid and ask levels. Positive skew raises the bid distance and lowers the ask distance.

The NumPy actor and critic share tanh layers of width 32 and 16. Inputs are scaled inventory, depth imbalance, VPIN, smoothed absolute price changes, time remaining and absolute scaled inventory. A VPIN proxy averages absolute signed volume fractions over the last six completed 12-lot buckets using submitted market flow. The categorical actions are distance pairs (1,1), (2,2), (1,3), (3,1), (2,4), (4,2) or abstention.

We mark wealth $W=C+qS$ and use reward $\Delta W-0.012(1+\mathrm{VPIN}+\hat\sigma)q^2$ with post-fill holdings and lagged risk signals. For loss $L=-W_T$ and empirical quantile $u$,

$$
R_\alpha=u+\frac{\mathbb E[(L-u)_+]}{1-\alpha},\qquad
\lambda\leftarrow\max(0,\lambda+0.002(R_{0.95}-35)).
$$

Safe subtracts $\lambda(L-u)_+/0.05$ from every undiscounted return-minus-value advantage before standardization. PPO fixes the multiplier at zero. With probability ratio $r$ the actor maximizes

$$
\mathbb E[\min(r\hat A,\mathrm{clip}(r,0.8,1.2)\hat A)].
$$

We use five full-batch Adam steps at 0.004 per update, with a value loss of 0.005 times squared error. Training spans 18 batches of 40 mixed episodes using tape seeds 0–719, initialization 13 and sampling seed 42. The two worst observations dominate each batch tail. Dual ascent provides a training signal without a feasibility guarantee.

## 4. Stress design

Each episode covers 120 half-second windows. Missing sides replenish three lots two ticks away. Limit events add one lot at a uniformly sampled distance of one to four ticks. Cancellations remove the oldest live background order on the specified side. Market requests carry one to four lots. At window close we withdraw strategy orders and reprice by clearing background liquidity on nonzero moves.

The reference move rounds Gaussian noise plus 0.075 times signed requested market volume. Normal noise has standard deviation 0.55 ticks. High volatility raises it to 1.8. Toxic flow adds 0.32 to slow self-excitation of each market channel and raises impact to 0.48. During the crash window from 45% to just before 52% of the horizon, three extra five-lot sells and a negative three-tick shock enter every interval. Prices therefore respond to requested flow even when displayed depth is exhausted.

We sample the learned policies with a common random stream per paired evaluation (seed plus 100000). An exploratory greedy replay produced identical terminal outcomes between the two neural policies. We report stochastic execution to evaluate the trained distributions. This choice followed inspection of the same seeds, so inference is exploratory. Each regime uses seeds 10000–10159.

![Stress and tail outcomes](reports/figures/stress.png)

## 5. Results

P&L, peak-to-trough maximum drawdown (DD) and loss CVaR use ticks. Negative loss CVaR means average profit even within that tail. CVaR uses terminal outcomes across seeds with fractional boundary weight. Other entries average episode statistics. Sharpe and Sortino divide mean wealth change by its population standard deviation or downside RMS and multiply by $\sqrt{120}$. Undefined ratios are omitted. Var is inventory variance. Fill divides executed lots by quoted lots. Cost averages negative signed reference movement per filled lot through window close. It excludes spread capture.

|Regime|Policy|P&L|Sharpe|Sortino|DD|CVaR95|CVaR99|Var|Fill|Cost|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Normal|AS|157.537|9.062|28.115|6.763|-114.000|-100.750|3.336|0.607|0.127|
|Normal|GLT|155.494|8.950|27.084|6.763|-115.250|-103.500|3.395|0.608|0.127|
|Normal|OBI|182.213|10.085|42.875|4.838|-134.375|-118.375|2.868|0.549|0.146|
|Normal|PPO|230.500|7.141|20.161|12.419|-149.250|-106.500|5.430|0.471|0.175|
|Normal|Safe|221.775|6.764|17.883|13.463|-141.250|-126.750|5.222|0.487|0.166|
|High volatility|AS|154.762|4.339|8.738|21.637|-75.500|-49.250|2.972|0.611|0.125|
|High volatility|GLT|153.244|4.272|8.566|22.044|-74.875|-48.000|3.014|0.612|0.124|
|High volatility|OBI|175.650|5.353|12.316|17.381|-91.000|-50.875|2.415|0.526|0.152|
|High volatility|PPO|227.750|3.560|6.965|40.587|-52.000|12.625|5.493|0.464|0.167|
|High volatility|Safe|219.094|3.151|5.844|46.281|-38.875|14.875|5.028|0.481|0.155|
|Toxic flow|AS|41.237|1.081|1.804|88.412|212.625|349.500|2.969|0.774|0.598|
|Toxic flow|GLT|39.144|1.036|1.710|89.219|215.375|336.625|2.974|0.775|0.598|
|Toxic flow|OBI|55.688|1.331|2.242|83.206|176.250|307.125|2.787|0.709|0.771|
|Toxic flow|PPO|114.600|1.329|2.440|147.812|276.125|377.875|6.323|0.648|0.957|
|Toxic flow|Safe|109.388|1.240|2.223|155.469|302.375|394.125|5.878|0.661|0.907|
|Flash crash|AS|102.375|4.013|9.939|57.562|22.000|38.500|3.917|0.623|0.205|
|Flash crash|GLT|101.031|3.957|9.844|57.913|26.000|41.250|3.976|0.624|0.204|
|Flash crash|OBI|122.831|4.284|11.744|61.000|12.625|32.875|3.463|0.570|0.234|
|Flash crash|PPO|162.825|3.596|10.326|90.350|36.750|53.250|6.257|0.489|0.292|
|Flash crash|Safe|112.400|2.479|7.013|120.000|68.500|85.500|5.706|0.501|0.259|

### Paired contrasts and ablation

Differences subtract the named comparator from Safe. The PPO comparison removes the dual penalty while retaining inventory shaping. Percentile intervals resample 160 paired differences 5,000 times. Wins count strictly higher P&L. Two-sided Wilcoxon signed-rank p-values refer to paired shifts under symmetry and are unadjusted for multiple comparisons. Positive tail differences indicate greater loss.

|Regime|Comparator|Mean Δ P&L|95% bootstrap CI|Wins|p|Δ CVaR95|
|---|---|---:|---:|---:|---:|---:|
|Normal|AS|64.24|[59.46, 69.13]|156|8.36e-28|-27.25|
|Normal|PPO|-8.72|[-12.39, -5.07]|49|1.3e-06|8.00|
|High volatility|AS|64.33|[53.03, 75.14]|135|1.63e-18|36.62|
|High volatility|PPO|-8.66|[-17.07, -0.20]|67|0.0298|13.13|
|Toxic flow|AS|68.15|[46.95, 90.43]|111|1.03e-07|89.75|
|Toxic flow|PPO|-5.21|[-20.21, 9.66]|71|0.443|26.25|
|Flash crash|AS|10.03|[-3.76, 24.84]|79|0.507|46.50|
|Flash crash|PPO|-50.42|[-60.55, -40.99]|24|3.11e-20|31.75|

Safe trades less frequently than AS and has higher inventory variance across the four scenarios. In normal flow its higher mean coincides with better terminal tail performance but larger intraday drawdowns. Under toxic flow the larger position swings coincide with worse adverse movement exposure and deeper losses in the tail. In a flash crash the mean difference interval spans zero and Safe wins fewer than half the paths. AS limits drawdown more effectively there.

The ablation gives little support for this particular constraint implementation. Safe reduces inventory variance relative to PPO yet worsens measured loss CVaR95 in every regime. Pooled held-out CVaR95 reaches **178.78 ticks** against a training target of 35. The two policies share a single initialization. Intervals reflect evaluation randomness only. The 99% tail represents just 1.6 episodes of probability mass per regime.

## 6. Scope

The external price, book refresh rule, bounded market sizes and free cancellation make spread capture unusually easy. Fees, impact from the strategy itself, liquidation costs, exchange outages and empirical calibration to real venues remain outside this experiment. The benchmark rules use fixed risk and arrival scales across regimes. A new independent evaluation set and several training initializations would be necessary to validate model selection.

## References

* Avellaneda & Stoikov (2008). High-frequency trading in a limit order book. [Quantitative Finance](https://doi.org/10.1080/14697680701381228)
* Guéant, Lehalle & Fernandez-Tapia (2013). Dealing with the inventory risk. [Mathematics and Financial Economics](https://arxiv.org/abs/1105.3115)
* Ogata (1981). On Lewis' simulation method for point processes. [IEEE Transactions on Information Theory](https://doi.org/10.1109/TIT.1981.1056305)
* Rockafellar & Uryasev (2000). Optimization of conditional value-at-risk. Journal of Risk.
* Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
