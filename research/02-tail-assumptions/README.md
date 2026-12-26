# Same volatility, different tails

**AXIOM Risk Auditor · Research Note 02 · Analytical experiment**

Can a heavy-tailed Student-t distribution yield *lower* VaR than a Gaussian at one confidence level and *higher* VaR at another, even when both have equal volatility?

## Design

One-day loss for a theoretical zero-mean return distribution with daily standard deviation 1%. Gaussian is compared with Student-t (5 degrees of freedom), rescaled by sqrt(3/5). No historical asset series, fitting, random draw or investment strategy. Confidence levels: 95%, 99%, 99.9%. VaR is the analytical upper loss quantile; ES is analytical conditional tail mean. The experiment calls AXIOM's actual [tail forecast](../../tail_forecasts.py) and [Student-t scaling](../../model_comparison.py) functions using SciPy distributions.

![Gaussian and Student-t risk at three confidence levels, loss expressed as percent of capital](tails.png)

| Confidence | Gaussian VaR | Student-t VaR | Gaussian ES | Student-t ES |
|---|---:|---:|---:|---:|
| 95% | 1.645% | 1.561% | 2.063% | 2.239% |
| 99% | 2.326% | 2.606% | 2.665% | 3.449% |
| 99.9% | 3.090% | 4.565% | 3.367% | 5.821% |

At 95%, Student-t VaR is lower despite higher ES. At 99% and 99.9%, both Student-t risk measures are higher in this particular design. Heavier tails change the full distribution, not just one quantile. This is an analytical comparison, not evidence that real market returns follow a Student-t distribution or that either model forecasts better. A fitted volatility and degrees of freedom can change the result.

## Reproduce

From repository root with NumPy and SciPy installed:
```bash
python research/02-tail-assumptions/experiment.py
python research/02-tail-assumptions/figures.py
```
The second command also requires Matplotlib. [Exact CSV](results.csv) · [Notebook](tail_assumptions.ipynb). The script asserts matched variance, valid tail order and the VaR crossover. Numeric CSV values should match within 1e-10 percentage points on comparable SciPy/NumPy versions; rendered pixels can differ by fonts and versions.

Review environment: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. The notebook cells were checked using the same Python interpreter; Jupyter kernel execution remains pending.

## Mathematical context

For normal loss mean −mu and standard deviation sigma, VaR = −mu + sigma z, ES = −mu + sigma phi(z)/alpha with z the normal upper quantile. For t loss, substitute scale = sigma sqrt((df−2)/df), t quantile q, and ES multiplier (df+q²)/(df−1) times t density(q)/alpha. These are implemented in the linked source.
