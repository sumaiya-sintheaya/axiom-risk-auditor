# Can a risk model pass a VaR backtest and still miss clustered losses?

**AXIOM Risk Auditor · Research Note 01**  
[Project home](https://github.com/sumaiya-sintheaya/axiom-risk-auditor) · [Experiment](experiment.py) · [Daily indicators](paths.csv) · [Results](results.csv)

Imagine two risk reports. Both show five days when losses exceeded the forecast limit over 500 trading days. In the first report the breaches came months apart. In the second, they all happened in one week. Would you give both reports the same verdict?

A 99% one-day Value at Risk (VaR) forecast implies a 1% breach probability. Five breaches in 500 days match that rate exactly. **The Kupiec test gives both reports the same p-value of 1.** To understand why that leaves a question open, move just one breach.

## Move day 350 to day 251

We construct three synthetic paths. A day counts as a breach if the loss strictly exceeds the VaR forecast. Every unlisted day has a zero indicator. We use no market prices or fitted models.

| Path | Breach days | Adjacent breach pairs |
|---|---|---:|
| Separated | 50, 150, 250, 350, 450 | 0 |
| One pair | 50, 150, 250, 251, 450 | 1 |
| Clustered | 248, 249, 250, 251, 252 | 4 |

![Breach timing across the 500 days and an enlarged view of days 246 through 254](timing.png)

In the middle path, the breach on day 250 is followed by another on day 251. After a breach, the next day is also a breach in 1 of 5 cases. After a quiet day, it happens in 4 of 494 cases. Those are sample proportions. Five observations provide very little information about the underlying probability.

## Three tests, three questions

We use a 5% significance level throughout. The table shows p-values. The first three columns use conventional asymptotic chi-square reference distributions. The last column is an exact, one-sided check explained below.

| Path | Kupiec frequency | Christoffersen independence | Joint coverage | Exact adjacency |
|---|---:|---:|---:|---:|
| Separated | 1.0000 | 0.7504 | 0.9507 | 1.0000 |
| One pair | 1.0000 | **0.0343** | 0.1065 | **0.0395** |
| Clustered | 1.0000 | **1.47 × 10⁻⁹** | **1.14 × 10⁻⁸** | **1.94 × 10⁻⁹** |

**Bold** indicates rejection at 5% for the individual test. A p-value of 1 does not establish that a model is correct.

- **Kupiec** asks whether the total breach rate is consistent with 1%. Rearranging days cannot affect its answer.
- **Christoffersen independence** asks whether yesterday’s breach status helps explain today’s. It only examines one lag.
- **Joint conditional coverage** tests the target rate and first-order independence together.

The middle path is the interesting case. Its frequency statistic is zero, so its independence and joint statistics are identical at 4.480. The independence test uses one degree of freedom and rejects above 3.841. The joint test uses two and rejects above 5.991. **The same statistic falls between the two thresholds.**

![The one-pair likelihood ratio lies between the two critical values](tests.png)

## How surprising is a consecutive pair?

With five breaches, the expected number of adjacent pairs under independent, equally likely placement conditional on the count is only 5 × 4 / 500 = 0.04. This makes large-sample approximations worth checking.

Under that null, every choice of five days is equally likely. To count the choices with no adjacent breaches, reserve one separating day between each successive pair of chosen days. That leaves a choice of five positions from 496. The exact chance of at least one adjacent pair is

$$
1-\frac{\binom{496}{5}}{\binom{500}{5}}=0.03952097.
$$

A five-day run can start on any of 496 days. Its exact probability is therefore 496 divided by the number of five-day selections, about 1.94 in a billion.

More generally, if there are $k$ breaches in $r$ runs over $n$ days, there are $k-r$ adjacent pairs. Split the breaches into positive run lengths and place the runs in distinct gaps around the quiet days. The number of paths is

$$
\binom{k-1}{r-1}\binom{n-k+1}{r}.
$$

The code sums the counts for paths with at least as many adjacent pairs as observed. This check specifically targets clustering. It is a different test from the two-sided likelihood-ratio comparison. For example, the separated path is perfectly periodic, yet neither the adjacency check nor the first-order test flags its 100-day cycle.

## Reproduce the likelihood ratios

Let $n_{ij}$ count transitions from yesterday’s state $i$ to today’s state $j$, where 1 means a breach. We use all 500 days for unconditional coverage and 499 transitions for independence. The first day has no predecessor.

| Path | 0 → 0 | 0 → 1 | 1 → 0 | 1 → 1 |
|---|---:|---:|---:|---:|
| Separated | 489 | 5 | 5 | 0 |
| One pair | 490 | 4 | 4 | 1 |
| Clustered | 493 | 1 | 1 | 4 |

Write $L(a,b;p)=a\log(1-p)+b\log(p)$ for the log likelihood of $a$ quiet days and $b$ breaches. Let $F(a,b)$ be its maximum at $p=b/(a+b)$. Zero-count terms contribute zero, including at boundary estimates.

$$
LR_{uc}=2[F(n-k,k)-L(n-k,k;0.01)]
$$

$$
LR_{ind}=2[F(n_{00},n_{01})+F(n_{10},n_{11})-F(n_{00}+n_{10},n_{01}+n_{11})]
$$

$$
LR_{cc}=LR_{uc}+LR_{ind}
$$

We use the common additive convention for joint coverage. Implementations that handle the initial day differently can produce small differences.

## What this changes in a risk report

A dashboard that says only “Pass” hides which question was tested. For the middle path, I would display **5 of 500 breaches · Frequency consistent with target · One adjacent pair · Review clustering**. A timeline lets readers see whether the warning reflects two days or a longer sequence.

These paths were selected to illustrate the tests. The results establish no ranking of AXIOM’s forecasting models, measure no loss severity and provide no estimate of how often a real model would fail. The tests share the same data. Their p-values should not be treated as independent confirmations.

**Question for reviewers** — If your dashboard had room for one warning alongside the breach count, would you report adjacent pairs, duration between breaches or another diagnostic? What failure would your choice catch?

## Run locally

From this directory, run the following with Python 3.9 or later.

```bash
python3 experiment.py
```

The script uses only the Python standard library. It writes both CSVs, checks the three transition tables, and verifies the counting formula by exhaustive enumeration for samples of 2–12 days with both states present. No download, API key or random seed is needed.

To regenerate the figures in an environment with Matplotlib installed, run `python3 figures.py`. The included figures were generated with Matplotlib 3.10.8.

## Method references

- Paul H. Kupiec (1995), *Techniques for Verifying the Accuracy of Risk Measurement Models*, Journal of Derivatives, 3(2), 73–84.
- Peter F. Christoffersen (1998), [Evaluating Interval Forecasts](https://doi.org/10.2307/2527341), International Economic Review, 39(4), 841–862.
- MathWorks, [Overview of VaR Backtesting](https://www.mathworks.com/help/risk/overview-of-var-backtesting.html), likelihood-ratio definitions and implementation context.
