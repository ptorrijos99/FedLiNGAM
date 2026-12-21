"""Spread of the cumulant-based and covariance-based coefficients of one edge.

For x_j = x_s + u_j (total effect 1), with x_s and u_j drawn from the same centred
family, the cumulant-ratio coefficient Cum(x_s, x_s, x_j) / Cum(x_s, x_s, x_s) and the
OLS coefficient Cov(x_s, x_j) / Var(x_s) both estimate 1. This draws 4000 samples of
each size N per family and records the robust spread of both estimates (the
interquartile range divided by 1.349), which the efficiency result compares.

Usage: python experiments/benchmark/efficiency.py
"""

import os

import numpy as np
import pandas as pd

OUT = "experiments/benchmark/results/efficiency.csv"
SIZES = [200, 500, 2000, 5000, 20000, 100000]
REPS = 4000
CHUNK = 200


def main():
    rng = np.random.default_rng(0)
    draw = {"exponential": lambda s: rng.exponential(1.0, s) - 1.0,
            "laplace": lambda s: rng.laplace(0.0, 1.0, s),
            "gamma": lambda s: rng.gamma(2.0, 1.0, s) - 2.0}
    rows = []
    for fam, f in draw.items():
        for n in SIZES:
            a, b = np.empty(REPS), np.empty(REPS)
            for lo in range(0, REPS, CHUNK):
                xs, u = f((CHUNK, n)), f((CHUNK, n))
                xj = xs + u
                xc = xs - xs.mean(axis=1, keepdims=True)
                jc = xj - xj.mean(axis=1, keepdims=True)
                a[lo:lo + CHUNK] = (xc ** 2 * jc).mean(axis=1) / (xc ** 3).mean(axis=1)
                b[lo:lo + CHUNK] = (xc * jc).mean(axis=1) / (xc ** 2).mean(axis=1)

            def spread(v):
                return np.subtract(*np.percentile(v - 1.0, [75, 25])) / 1.349

            rows.append(dict(family=fam, n=n, alpha=spread(a), beta=spread(b)))
            print(f"{fam:12s} N={n:6d}  cumulant {rows[-1]['alpha']:.4f}  OLS {rows[-1]['beta']:.4f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
