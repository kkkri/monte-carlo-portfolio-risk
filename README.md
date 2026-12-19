# Monte Carlo Portfolio Risk: Cholesky Simulation, Minimum Variance Optimisation and VaR

A Python project that builds a small portfolio risk engine on real stock market data. It has three parts:

1. **Correlated Monte Carlo simulation**, using a **Cholesky factorisation I implemented by hand**
2. **Minimum variance portfolio optimisation** (Modern Portfolio Theory)
3. **Value at Risk (VaR)** and **Expected Shortfall (CVaR)**, with a regulatory-style backtest

The worked example is a two-stock portfolio of **NVIDIA (NVDA)** and **ExxonMobil (XOM)**.

## Project structure

```
├── portfolio_risk_monte_carlo.ipynb   # Main notebook: code, outputs and plots
├── FD-GCA-M2_stocks.csv               # Daily adjusted close prices, 18 large-cap US stocks
└── README.md
```

## Dataset

| Item | Detail |
|---|---|
| Universe | 18 large-cap US stocks: AAPL, AMZN, BA, CAT, CVX, DUK, F, GOOGL, JNJ, JPM, KO, MSFT, NVDA, PFE, PG, V, WMT, XOM |
| Price history | 3 Jan 2000 to 21 Nov 2025 (6,513 trading days) |
| Returns used | Daily simple returns, 20 Mar 2008 to 21 Nov 2025 (4,449 days on which all 18 stocks have data) |
| Pair analysed | NVDA and XOM. Historical return correlation: **0.2997** |

## Methodology

### 1. Correlated simulation via Cholesky factorisation
A symmetric positive-definite correlation matrix **A** can be factored as **A = LLᵀ**, where **L** is lower triangular. Multiplying independent standard normal draws **Z** by **L** gives samples **X = LZ** with exactly the target correlation.

I implemented the **Cholesky–Banachiewicz algorithm** from scratch, without `np.linalg.cholesky`:

$$L_{ii} = \sqrt{A_{ii} - \sum_{k<i} L_{ik}^2}, \qquad L_{ij} = \frac{1}{L_{jj}}\Big(A_{ij} - \sum_{k<j} L_{ik}L_{jk}\Big)$$

The hand-coded factor matches NumPy's built-in routine **to machine precision** (maximum difference 0.0).

**Convergence of the simulated correlation** (historical = 0.2997):

| Samples | Simulated − historical gap |
|---|---|
| 100 | 0.0527 |
| 1,000 | 0.0032 |
| 3,000 | 0.0144 |
| 5,000 | 0.0154 |

The gap doesn't shrink steadily as the sample grows. Monte Carlo error falls roughly as 1/√n only on average; any single random draw can land closer or further away.

### 2. Minimum variance portfolio
The weights that minimise portfolio variance:

$$\mathbf{w} = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^T\Sigma^{-1}\mathbf{1}}$$

| Metric (1,000 simulated draws) | Value |
|---|---|
| Optimal weights | NVDA **48.56%**, XOM **51.44%** |
| Effective number of assets, 1/Σwᵢ² | **1.998** (almost perfectly balanced) |
| Risk reduction vs 50/50 portfolio | 0.022% |
| Marginal contribution to risk (NVDA) | 0.8019 |

At the minimum variance point, each asset's marginal contribution to risk equals the portfolio's own standard deviation. That is the first-order condition for the optimum, and it shows up in the results. With a correlation of only 0.30, diversification brings risk to about **20% below either stock held alone**.

### 3. Value at Risk and Expected Shortfall
VaR is the negated lower-tail percentile of the simulated portfolio return distribution: VaR₉₅ = −Q₀.₀₅(Rₚ). Expected Shortfall is the average loss on the days that breach VaR.

| Metric (3,000 simulated draws) | 95% | 99% |
|---|---|---|
| Value at Risk | 1.296 | 1.829 |
| Expected Shortfall | 1.650 | 2.115 |
| ES / VaR ratio | 1.27 | **1.157** |
| VaR exceedances (backtest) | **150 / 3,000 = 5.0%** | — |

The exceedance rate is exactly 5%, as a correctly calibrated 95% VaR should produce. This is the count that Basel III backtesting is based on.

> **Note on units:** the simulation reproduces the *correlation structure* using unit-variance draws. Risk figures are therefore in standard-deviation units, not percentage returns. To get daily return terms, multiply each asset's draws by its historical volatility before weighting.

## Key takeaways
- A hand-written Cholesky factorisation can match a production linear-algebra library exactly, and it shows how correlation is built into Monte Carlo draws.
- Two stocks with low correlation, one in tech and one in energy, give large diversification benefits.
- VaR only gives a threshold. Expected Shortfall shows how bad losses get beyond it, which is why Basel's FRTB rules (Fundamental Review of the Trading Book) moved market-risk capital from VaR to ES.

## How to run

```bash
git clone https://github.com/kkkri/monte-carlo-portfolio-risk.git
cd monte-carlo-portfolio-risk
pip install pandas numpy matplotlib seaborn jupyter
jupyter notebook portfolio_risk_monte_carlo.ipynb
```

## Tech stack
Python · NumPy (linear algebra) · pandas · Matplotlib · Seaborn · Jupyter

## Author
**Karissa Berti Khonglam**, B.Tech + M.Tech (Dual Degree), Computer Science & Engineering, IIT Delhi
GitHub: [@kkkri](https://github.com/kkkri)

*Built as part of the MScFE 600 Financial Data module at WorldQuant University.*
