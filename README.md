# StatSolve

Browser calculators for the methods taught in an undergraduate statistics degree. Enter your numbers and get the result with a chart. The calculations are written in plain Python, without NumPy or SciPy, so each method can be read in [`app.py`](app.py).

![StatSolve showing descriptive statistics for a small sample](docs/screenshot.jpg)

## Methods

| Area | Calculators |
| :-- | :-- |
| Basics | Descriptive statistics, permutations and combinations, binomial, normal |
| Relationships | Linear regression, correlation matrix, OLS diagnostics, logistic regression |
| Inference | z-test, t-test, t confidence interval |
| Applied | Index numbers, life table, Kaplan-Meier survival |
| Advanced | Markov chain, time series, principal component analysis |

## Run it locally

```bash
git clone https://github.com/Jokhrof-Doha/StatSolve.git
cd StatSolve
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000.
