"""FedRCD-X with the fourth-order score divided by the fourth cumulants of both variables.

    python experiments/benchmark/normalised.py single|mixed|gaussian|weakened|bnlearn [--p 20] [--n 2000] [--first 0] [--seeds 10]

`Published` is run on raw and on standardised data. `Normalised` gives the same order on both. `KurtSort` takes in each
round the variable with the largest absolute excess kurtosis. `weakened` gives heavier tails to the disturbances of the
later variables, so that the kurtosis follows the causal order less closely.
The pooled statistics are the sums over the clients, so that the order does not depend on how the rows are divided.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.benchmark import data as D                            # noqa: E402
from experiments.benchmark.grids import PGM_DISTS                      # noqa: E402
from experiments.deployment.common import ancestral_accuracy           # noqa: E402

GRAPHS = ("asia", "sachs", "child", "insurance", "water", "mildew", "alarm", "barley")


def cumulants(X):
    """k-statistics: c4 (p,), c31[i, j] = k(i, i, i, j), c22 and the covariance."""
    n = len(X)
    X = X - X.mean(0)
    X2 = X * X
    S2 = X.T @ X
    v = np.diag(S2)
    f = n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))
    h = 1 / ((n - 2) * (n - 3))
    c31 = f * ((X2 * X).T @ X) - 3 * h * v[:, None] * S2
    c22 = f * (X2.T @ X2) - h * (np.outer(v, v) + 2 * S2 ** 2)
    return np.diag(c31).copy(), c31, c22, S2 / (n - 1)


def row_scores(X, kind):
    c4, c31, c22, S = cumulants(X)
    a = np.abs(c4) + 1e-12
    if kind == "kurtosis":
        return -a / np.diag(S) ** 2, S
    T = np.abs(c4[:, None] * c31.T - c22 * c31)
    np.fill_diagonal(T, 0)
    return (T / np.outer(a ** 1.25, a ** 0.75) if kind == "normalised" else T).sum(1), S


def order(X, kind):
    active, out = list(range(X.shape[1])), []
    while len(active) > 1:
        t, S = row_scores(X, kind)
        s = int(np.argmin(t))
        out.append(active[s])
        r = [j for j in range(len(active)) if j != s]
        X = X[:, r] - np.outer(X[:, s], S[r, s] / S[s, s])
        active = [active[j] for j in r]
    return out + active


def weakened_cell(p, n, K, seed):
    """All variables are leptokurtic, with disturbances of heavier tails the later they are in the order."""
    rng = np.random.default_rng(9000 + seed)
    B = D._random_B(rng, p, 0.2)
    E = []
    for i in range(p):
        z = rng.normal(size=n)
        e = np.sign(z) * np.abs(z) ** (1.3 + 1.7 * (i / (p - 1)) ** 0.5)
        E.append((e - e.mean()) / e.std())
    return D._split_data(D._mix(rng, B, np.stack(E), n), K, np.random.default_rng(seed)), B


def cells(kind, p, n, seeds):
    families = [d for d in PGM_DISTS if d != "mixed"]
    for s in seeds:
        if kind == "bnlearn":
            for g in GRAPHS:
                for f in families + ["mixed"]:
                    yield (g, f, s, *D.bnlearn_cell(g, n, 10, f, s)[:2])
        elif kind == "gaussian":
            yield ("er", kind, s, *D.gaussianity_cell(p, n, 10, 0.0, 0.2, s)[:2])
        elif kind == "weakened":
            yield ("er", kind, s, *weakened_cell(p, n, 10, s))
        else:
            for f in families if kind == "single" else ["mixed"]:
                yield ("er", f, s, *D.pgm_cell(p, n, 10, f, 0.2, s)[:2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", choices=["single", "mixed", "gaussian", "weakened", "bnlearn"])
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = []
    for g, f, s, clients, B in cells(a.cell, a.p, a.n, range(a.first, a.first + a.seeds)):
        raw, std = np.vstack(clients), np.vstack(D.standardise(clients))
        for m, o in {"Published, raw": order(raw, "published"), "Published": order(std, "published"),
                     "Normalised": order(std, "normalised"), "KurtSort": order(std, "kurtosis")}.items():
            rows.append(dict(cell=a.cell, graph=g, dist=f, p=len(B), n=a.n, seed=s, method=m, anc_acc=ancestral_accuracy(B, o)))
    df = pd.DataFrame(rows)
    out = a.out or f"experiments/benchmark/results/normalised_{a.cell}_{a.p}_{a.n}_{a.first}.csv"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby([df.dist == "mixed", "method"]).anc_acc.agg(["mean", "sem"]).round(3).to_string())
