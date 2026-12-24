# When does a tail penalty protect a liquidity provider?

**A paired simulation study of queue priority, clustered flow and inventory risk**

## Abstract

We compare a constrained neural market maker with three analytical rules and an otherwise identical policy without a tail penalty. The experiment uses six interacting order streams and integer-price execution. At zero delay, pooled loss CVaR95 in ticks is **224.57 [164.98, 291.28]** for Safe-PPO and **178.58 [124.54, 235.94]** for PPO (means with 95% intervals). We evaluate frozen stochastic policies under four quote delays to separate sensitivity to arrival order from training noise.

## 1. Exchange and identification

The question is whether optimizing a terminal tail objective improves realized protection at a fixed position limit. Each strategy sees the same exogenous order requests for a given regime and seed. Its own queue priority changes subsequent executions. We replay separate C++ books to prevent interference between strategies. Each price level holds an arrival-ordered list. An ID index points to live nodes. Marketable orders execute at resting prices and FOK checks eligible volume before mutating any level. A Python arrival heap permits message-specific delays. A Fenwick tree indexes remaining volume by FIFO slot, giving logarithmic prefix queries within a level. Level totals make depth and FOK checks independent of queue length. Sparse trees rebuild after removals without invalidating order iterators.

A warmed five-run median on 300,000 prebuilt Python messages gives **3,470,858 native versus 1,257,075 reference events/s (2.76×)**. Each six-message cycle submits three limits, sweeps two bids with a market order, partially consumes an ask via IOC and cancels the balance. Timing includes Python dispatch and trade conversion. It excludes tape construction and the gateway. This shallow-book rate depends on workload and hardware. [Raw timings](reports/benchmark.json)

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

The CPU PyTorch actor, reward critic and tail critic each have independent tanh layers of widths 128 and 64. Inputs are scaled inventory, depth imbalance, VPIN, smoothed absolute price changes, time remaining and absolute scaled inventory. A VPIN proxy averages absolute signed volume fractions over the last six completed 12-lot buckets using submitted market flow. The categorical actions are distance pairs (1,1), (2,2), (1,3), (3,1), (2,4), (4,2) or abstention.

We mark wealth $W=C+qS$ and use reward $\Delta W-0.012(1+\mathrm{VPIN}+\hat\sigma)q^2$ with post-fill holdings and lagged risk signals. For loss $L=-W_T$ and empirical quantile $u$,

$$
Z=(L-u)_+/(1-\alpha),\qquad R_\alpha=u+\mathbb E[Z].
$$

The reward critic uses finite-horizon GAE with unit discount, terminal value zero and $\lambda=0.95$. The tail critic predicts the terminal excess loss from each state. We compute

$$
A^r_t=\sum_{j=t}^{T-1}0.95^{j-t}(r_j+V_r(s_{j+1})-V_r(s_j)),\qquad
A_t=(A^r_t-\eta[Z-V_c(s_t)])/50.
$$

The common fixed divisor preserves relative reward and risk units across minibatches. The critics regress the GAE return and realized excess respectively, in units of 100 and 1,000 ticks, converted back before computing advantages. The PID controller operates on $e_k=(R_{0.95}-35)/100$ with zero initial state and projection $P$ onto $[0,2]$.

$$
I_k=P(I_{k-1}+0.03e_k),\qquad \eta_k=P(0.08e_k+I_k+0.01(e_k-e_{k-1})).
$$

Safe-PPO uses this multiplier and PPO fixes it at zero. Both fit both critics. With action probability ratio $r$ the actor maximizes

$$
\mathbb E[\min(rA,\mathrm{clip}(r,0.8,1.2)A)+0.01 H(\pi)].
$$

Each run uses 40 updates of 64 zero-delay episodes, four epochs per update, minibatches up to 1,024 transitions, Adam at 0.0004 and separate gradient norm caps of 0.5. The mixed training distribution allocates equal counts to all regimes. Training seeds 17, 43 and 89 each generate 2,560 tapes from seed $10000s$ onward. Within each seed PPO and Safe-PPO share initialization, tapes, action uniforms and minibatch permutations. We retain the final checkpoints. Each batch tail represents 3.2 episodes.

![Thin lines show training seeds and thick lines show means](reports/figures/training.png)

## 4. Stress design

Each episode covers 120 half-second windows. Missing sides replenish three lots two ticks away. Limit events add one lot at a uniformly sampled distance of one to four ticks. Cancellations remove the oldest live background order on the specified side. Market requests carry one to four lots. At window close we withdraw strategy orders and reprice by clearing background liquidity on nonzero moves.

The reference move rounds Gaussian noise plus 0.075 times signed requested market volume. Normal noise has standard deviation 0.55 ticks. High volatility raises it to 1.8. Toxic flow adds 0.32 to slow self-excitation of each market channel and raises impact to 0.48. During the crash window from 45% to just before 52% of the horizon, three extra five-lot sells and a negative three-tick shock enter every interval. Prices therefore respond to requested flow even when displayed depth is exhausted.

We retain within-window Ogata timestamps in milliseconds. A heap orders submitted quotes by arrival time and sequence. Before processing each background event we release all due messages. Quotes win exact time ties. Exchange-side expiry occurs at the window boundary for every delay. Injected sells arrive at 10, 25 and 45 ms. The experiment models one-way order-entry delay in simulated exchange time. Market data and expiry have no added lag.

Evaluation uses new tape seeds 30000–30199 in each regime and action uniforms seeded one million above each tape ID. Across delays and regimes this gives 28,800 episode records (three analytical rules and six trained checkpoints per tape). Training and evaluation seed ranges are disjoint.

## 5. Estimates and uncertainty

Tables report means with **[95% percentile intervals]** from 2,000 crossed bootstrap replicates seeded at 756. We independently resample training IDs and evaluation IDs with replacement, retaining their Cartesian product. Each draw keeps the same IDs across strategies, delays and regimes. Baselines only resample tapes. We calculate loss CVaR per checkpoint and then average over checkpoints. Pooled CVaR takes the worst fraction of the combined equal-weight regime mixture within each checkpoint. A per-regime 99% tail uses only two tapes. The small number of training seeds limits inference on optimization variability.

P&L, peak-to-trough maximum drawdown (DD) and loss CVaR use ticks. Negative loss CVaR indicates average profit even in the tail. Sharpe and Sortino divide mean wealth change by its population standard deviation or downside RMS and multiply by $\sqrt{120}$. Var is inventory variance. Fill divides executed lots by quoted lots. Cost averages negative signed reference movement per filled lot through window close. It excludes spread capture.

### Zero-delay stress test

![Terminal outcome and tail loss with crossed intervals](reports/figures/stress.png)

|Regime|Policy|P&L|CVaR95|CVaR99|DD|
|---|---|---:|---:|---:|---:|
|Normal|AS|158.27 [155.55, 161.05]|-112.50 [-121.00, -105.40]|-102.00 [-111.50, -99.00]|7.03 [6.36, 7.67]|
|Normal|GLT|155.88 [153.27, 158.63]|-108.30 [-117.30, -103.70]|-101.00 [-107.00, -97.00]|7.10 [6.41, 7.75]|
|Normal|OBI|181.75 [178.79, 184.76]|-136.00 [-143.90, -129.60]|-126.00 [-135.00, -126.00]|5.25 [4.71, 5.78]|
|Normal|PPO|232.90 [227.91, 238.09]|-148.23 [-160.67, -139.47]|-131.50 [-146.01, -123.67]|11.07 [10.14, 12.04]|
|Normal|Safe-PPO|182.05 [174.38, 189.38]|-104.13 [-121.43, -87.40]|-87.67 [-108.33, -69.67]|12.45 [11.47, 13.45]|
|High volatility|AS|156.26 [150.78, 161.65]|-72.10 [-83.60, -62.70]|-56.50 [-72.00, -48.00]|22.23 [20.36, 24.15]|
|High volatility|GLT|154.23 [148.82, 159.51]|-68.80 [-82.10, -60.50]|-54.50 [-67.51, -48.00]|22.39 [20.55, 24.25]|
|High volatility|OBI|174.79 [169.54, 179.94]|-95.20 [-104.70, -90.40]|-86.50 [-96.00, -83.00]|18.25 [16.62, 19.98]|
|High volatility|PPO|228.47 [219.78, 237.73]|-79.47 [-105.33, -60.70]|-44.17 [-78.17, -29.00]|37.01 [33.91, 40.34]|
|High volatility|Safe-PPO|179.71 [169.92, 189.81]|-34.43 [-61.30, -9.90]|10.33 [-37.01, 34.00]|41.79 [38.20, 45.42]|
|Toxic flow|AS|39.01 [23.10, 53.88]|257.10 [199.70, 334.51]|403.00 [236.50, 527.00]|91.08 [79.83, 103.45]|
|Toxic flow|GLT|35.94 [19.58, 51.50]|270.10 [199.09, 355.30]|432.50 [246.49, 582.00]|93.29 [81.86, 105.98]|
|Toxic flow|OBI|54.55 [37.71, 69.74]|256.80 [182.80, 346.31]|415.00 [239.95, 559.00]|88.86 [77.82, 101.71]|
|Toxic flow|PPO|116.81 [90.02, 142.51]|381.87 [268.29, 488.43]|592.83 [374.48, 667.33]|147.15 [132.19, 163.87]|
|Toxic flow|Safe-PPO|84.81 [56.78, 110.63]|444.83 [315.76, 552.67]|629.67 [465.13, 693.67]|146.94 [131.07, 165.69]|
|Flash crash|AS|102.22 [93.48, 110.68]|20.10 [2.70, 32.50]|43.50 [19.50, 52.00]|56.92 [50.59, 63.79]|
|Flash crash|GLT|99.36 [90.52, 107.86]|25.10 [7.90, 39.50]|54.00 [22.50, 54.00]|57.66 [51.19, 64.70]|
|Flash crash|OBI|120.92 [112.07, 129.68]|3.00 [-12.70, 13.90]|22.50 [4.50, 26.00]|60.36 [53.65, 67.47]|
|Flash crash|PPO|207.57 [190.45, 223.52]|10.80 [-22.13, 37.00]|55.00 [12.50, 63.33]|58.17 [48.20, 68.51]|
|Flash crash|Safe-PPO|116.98 [98.92, 135.14]|80.00 [55.36, 107.00]|123.33 [77.17, 147.00]|88.89 [75.63, 102.32]|
|Pooled|AS|113.94 [108.85, 119.03]|138.90 [99.47, 181.53]|272.25 [205.37, 360.50]|44.32 [40.99, 48.11]|
|Pooled|GLT|111.35 [106.21, 116.50]|142.77 [104.57, 185.80]|287.00 [210.50, 384.25]|45.11 [41.70, 48.99]|
|Pooled|OBI|133.00 [127.54, 138.43]|128.92 [87.92, 172.78]|277.25 [193.37, 376.00]|43.18 [39.68, 47.00]|
|Pooled|PPO|196.44 [187.22, 205.22]|178.58 [124.54, 235.94]|412.75 [291.06, 526.74]|63.35 [58.26, 68.58]|
|Pooled|Safe-PPO|140.89 [131.77, 149.76]|224.57 [164.98, 291.28]|482.96 [340.48, 581.01]|72.52 [66.90, 78.29]|

<details>
<summary>Risk-adjusted performance, inventory and execution</summary>

|Regime|Policy|Sharpe|Sortino|Var|Fill|Cost|
|---|---|---:|---:|---:|---:|---:|
|Normal|AS|8.89 [8.61, 9.17]|26.58 [24.64, 28.57]|3.33 [3.11, 3.55]|0.61 [0.60, 0.61]|0.13 [0.12, 0.13]|
|Normal|GLT|8.78 [8.50, 9.07]|25.49 [23.63, 27.41]|3.36 [3.14, 3.58]|0.61 [0.61, 0.62]|0.13 [0.12, 0.13]|
|Normal|OBI|9.92 [9.66, 10.21]|40.39 [37.01, 44.12]|2.73 [2.55, 2.92]|0.55 [0.55, 0.56]|0.15 [0.14, 0.15]|
|Normal|PPO|7.57 [7.31, 7.82]|22.85 [21.03, 24.79]|4.96 [4.58, 5.35]|0.49 [0.48, 0.50]|0.17 [0.16, 0.18]|
|Normal|Safe-PPO|6.24 [5.87, 6.59]|16.65 [15.20, 18.12]|4.88 [4.52, 5.28]|0.52 [0.51, 0.53]|0.16 [0.15, 0.17]|
|High volatility|AS|4.31 [4.10, 4.51]|8.49 [7.82, 9.18]|2.96 [2.77, 3.16]|0.61 [0.61, 0.62]|0.12 [0.11, 0.14]|
|High volatility|GLT|4.24 [4.04, 4.44]|8.28 [7.61, 8.96]|2.98 [2.78, 3.18]|0.61 [0.61, 0.62]|0.12 [0.11, 0.14]|
|High volatility|OBI|5.26 [5.03, 5.49]|12.01 [10.98, 13.14]|2.31 [2.16, 2.47]|0.53 [0.53, 0.54]|0.16 [0.14, 0.17]|
|High volatility|PPO|3.85 [3.64, 4.06]|7.51 [6.92, 8.13]|4.86 [4.49, 5.25]|0.48 [0.47, 0.49]|0.17 [0.16, 0.19]|
|High volatility|Safe-PPO|3.04 [2.86, 3.22]|5.64 [5.20, 6.09]|4.75 [4.36, 5.15]|0.52 [0.50, 0.53]|0.16 [0.14, 0.18]|
|Toxic flow|AS|1.15 [0.89, 1.41]|1.98 [1.56, 2.41]|2.76 [2.56, 2.98]|0.78 [0.77, 0.78]|0.59 [0.58, 0.61]|
|Toxic flow|GLT|1.09 [0.83, 1.35]|1.89 [1.47, 2.32]|2.79 [2.58, 3.01]|0.78 [0.77, 0.78]|0.59 [0.57, 0.61]|
|Toxic flow|OBI|1.45 [1.17, 1.73]|2.51 [2.03, 2.98]|2.64 [2.46, 2.85]|0.71 [0.70, 0.72]|0.76 [0.74, 0.78]|
|Toxic flow|PPO|1.49 [1.22, 1.76]|2.65 [2.20, 3.14]|5.09 [4.72, 5.51]|0.67 [0.66, 0.68]|0.88 [0.85, 0.91]|
|Toxic flow|Safe-PPO|1.15 [0.90, 1.40]|2.16 [1.73, 2.62]|4.77 [4.41, 5.15]|0.69 [0.68, 0.71]|0.81 [0.77, 0.86]|
|Flash crash|AS|4.03 [3.62, 4.43]|9.39 [7.99, 10.97]|3.80 [3.56, 4.05]|0.62 [0.62, 0.63]|0.20 [0.19, 0.21]|
|Flash crash|GLT|3.94 [3.54, 4.36]|9.00 [7.66, 10.51]|3.81 [3.57, 4.05]|0.62 [0.62, 0.63]|0.20 [0.19, 0.21]|
|Flash crash|OBI|4.35 [3.94, 4.78]|11.05 [9.20, 13.18]|3.33 [3.12, 3.56]|0.57 [0.56, 0.57]|0.23 [0.23, 0.24]|
|Flash crash|PPO|4.96 [4.51, 5.39]|15.94 [13.69, 18.22]|5.96 [5.54, 6.40]|0.51 [0.50, 0.51]|0.29 [0.28, 0.31]|
|Flash crash|Safe-PPO|2.92 [2.44, 3.38]|8.58 [6.79, 10.29]|5.67 [5.27, 6.13]|0.54 [0.52, 0.55]|0.26 [0.24, 0.28]|
|Pooled|AS|4.60 [4.40, 4.79]|11.61 [10.79, 12.43]|3.21 [3.04, 3.39]|0.66 [0.65, 0.66]|0.26 [0.25, 0.27]|
|Pooled|GLT|4.51 [4.32, 4.71]|11.17 [10.38, 12.00]|3.23 [3.06, 3.41]|0.66 [0.65, 0.66]|0.26 [0.25, 0.27]|
|Pooled|OBI|5.24 [5.05, 5.45]|16.49 [15.28, 17.85]|2.76 [2.61, 2.90]|0.59 [0.59, 0.60]|0.32 [0.32, 0.33]|
|Pooled|PPO|4.47 [4.28, 4.65]|12.24 [11.41, 13.11]|5.22 [4.91, 5.51]|0.54 [0.53, 0.54]|0.38 [0.37, 0.39]|
|Pooled|Safe-PPO|3.34 [3.14, 3.54]|8.26 [7.61, 8.92]|5.02 [4.74, 5.33]|0.57 [0.55, 0.58]|0.35 [0.33, 0.37]|

</details>

### Paired policy ablation

Differences subtract each comparator from Safe-PPO. Positive tail differences indicate worse protection. P-values are unadjusted two-sided Wilcoxon signed-rank tests on within-tape P&L differences averaged over training seeds. These tests condition on the fitted policies and assume symmetry. The crossed intervals also capture training variation.

|Regime|Comparator|Δ P&L|Δ CVaR95|P&L p|
|---|---|---:|---:|---:|
|Normal|AS|23.78 [16.11, 30.70]|8.37 [-8.40, 26.67]|1.69e-24|
|Normal|PPO|-50.85 [-58.22, -44.44]|44.10 [28.36, 61.07]|2.34e-34|
|High volatility|AS|23.44 [15.05, 32.81]|37.67 [10.09, 63.70]|1.81e-10|
|High volatility|PPO|-48.77 [-56.60, -41.23]|45.03 [21.16, 69.21]|1.97e-27|
|Toxic flow|AS|45.81 [26.67, 65.42]|187.73 [97.63, 260.11]|2.06e-08|
|Toxic flow|PPO|-31.99 [-46.47, -18.34]|62.97 [17.50, 111.90]|3.4e-08|
|Flash crash|AS|14.75 [-1.03, 29.96]|59.90 [32.47, 91.27]|0.0279|
|Flash crash|PPO|-90.59 [-102.07, -79.21]|69.20 [39.37, 100.53]|1.29e-32|
|Pooled|AS|26.95 [20.47, 33.82]|85.67 [47.50, 121.63]|3.35e-14|
|Pooled|PPO|-55.55 [-61.19, -49.93]|45.98 [19.22, 74.00]|1.09e-33|

Safe-PPO earns more than AS on average in every regime. In the crash the crossed interval for the P&L difference includes zero, even though the conditional signed-rank test detects a shift. AS has a lower estimated loss CVaR95 throughout. The difference is most pronounced under toxic flow, where sustained directional trading leaves the neural policy carrying more variable inventory.

The controlled comparison with PPO gives a negative result. The PID policy sacrifices mean P&L and increases tail loss in every regime. Its pooled loss CVaR95 exceeds the 35-tick budget even at the lower confidence bound. Lower average adverse cost per fill does not ensure lower terminal losses. The dual reaches its cap during training, and the sparse tail samples leave substantial uncertainty about the gradient. We cannot infer convergence or attribute the failure to one optimizer component from this comparison.

### Quote-entry latency

![Rows give four regimes and shading gives pointwise 95% intervals](reports/figures/latency.png)

|Policy|Delay (ms)|Pooled P&L|Cost|Fill|
|---|---:|---:|---:|---:|
|AS|0|113.94 [108.85, 119.03]|0.26 [0.25, 0.27]|0.66 [0.65, 0.66]|
|AS|5|112.79 [107.66, 117.90]|0.26 [0.26, 0.27]|0.65 [0.65, 0.66]|
|AS|20|108.64 [103.33, 113.83]|0.27 [0.26, 0.28]|0.64 [0.64, 0.65]|
|AS|50|112.22 [106.59, 117.84]|0.27 [0.26, 0.28]|0.62 [0.61, 0.62]|
|GLT|0|111.35 [106.21, 116.50]|0.26 [0.25, 0.27]|0.66 [0.65, 0.66]|
|GLT|5|110.03 [104.79, 115.24]|0.26 [0.26, 0.27]|0.65 [0.65, 0.66]|
|GLT|20|106.13 [100.86, 111.32]|0.27 [0.26, 0.28]|0.64 [0.64, 0.65]|
|GLT|50|109.98 [104.27, 115.55]|0.27 [0.26, 0.28]|0.62 [0.61, 0.62]|
|OBI|0|133.00 [127.54, 138.43]|0.32 [0.32, 0.33]|0.59 [0.59, 0.60]|
|OBI|5|131.80 [126.10, 137.37]|0.33 [0.32, 0.33]|0.59 [0.58, 0.59]|
|OBI|20|127.87 [122.30, 133.45]|0.33 [0.32, 0.34]|0.58 [0.58, 0.59]|
|OBI|50|131.66 [125.64, 137.52]|0.33 [0.32, 0.34]|0.56 [0.56, 0.57]|
|PPO|0|196.44 [187.22, 205.22]|0.38 [0.37, 0.39]|0.54 [0.53, 0.54]|
|PPO|5|194.91 [185.73, 203.96]|0.38 [0.37, 0.39]|0.53 [0.53, 0.54]|
|PPO|20|190.36 [181.00, 199.55]|0.39 [0.37, 0.40]|0.53 [0.52, 0.53]|
|PPO|50|193.59 [184.18, 202.97]|0.38 [0.36, 0.39]|0.51 [0.51, 0.52]|
|Safe-PPO|0|140.89 [131.77, 149.76]|0.35 [0.33, 0.37]|0.57 [0.55, 0.58]|
|Safe-PPO|5|139.41 [130.35, 148.49]|0.35 [0.33, 0.37]|0.56 [0.55, 0.58]|
|Safe-PPO|20|135.69 [126.59, 144.72]|0.36 [0.34, 0.38]|0.56 [0.54, 0.57]|
|Safe-PPO|50|138.24 [128.76, 147.45]|0.35 [0.33, 0.37]|0.54 [0.53, 0.55]|

Fill ratios fall with delay for all five policies. In normal, high-volatility and toxic flow, mean P&L falls as quotes arrive later. In the crash scenario the longest delay instead raises mean P&L and lowers adverse cost. At 50 ms, all three forced sells in each shock window precede the strategy quote. Missing those executions shields the maker from part of the subsequent markdown. This timing effect explains why a monotone decay model would misrepresent the pooled curves.

## 6. Scope

The reference price is exogenous to the strategy. Displayed liquidity refreshes after price changes. Bounded market sizes, free cancellation, zero fees and marking open positions at the final reference can overstate realizable profits. Fixed risk parameters may disadvantage analytical baselines. The crash timing is deterministic, and the delay grid straddles the injected burst. Generalization to real venues requires independent validation on timestamped orders.

## References

* Avellaneda & Stoikov (2008). High-frequency trading in a limit order book. [Quantitative Finance](https://doi.org/10.1080/14697680701381228)
* Guéant, Lehalle & Fernandez-Tapia (2013). Dealing with the inventory risk. [Mathematics and Financial Economics](https://arxiv.org/abs/1105.3115)
* Ogata (1981). On Lewis' simulation method for point processes. [IEEE Transactions on Information Theory](https://doi.org/10.1109/TIT.1981.1056305)
* Rockafellar & Uryasev (2000). Optimization of conditional value-at-risk. Journal of Risk.
* Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)

* Schulman et al. (2016). [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
* Stooke et al. (2020). [Responsive Safety in Reinforcement Learning by PID Lagrangian Methods](https://proceedings.mlr.press/v119/stooke20a.html)
