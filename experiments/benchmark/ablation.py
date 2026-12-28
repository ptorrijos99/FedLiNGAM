"""Score order x deflation coefficient x place of the deflation, on raw and standardised data.

    python experiments/benchmark/ablation.py [--p 20] [--first 0] [--seeds 10] [--rows]

`tested` deflates only the variables whose correlation with the source is significant at the 5% level.
--rows checks instead that the orders do not depend on how the rows are divided among the clients
(at random or along the first principal direction, 200 samples per client).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.benchmark.data import pgm_cell, regime, standardise                                   # noqa: E402
from experiments.benchmark.grids import PGM_DISTS                                                      # noqa: E402
from experiments.deployment.common import ancestral_accuracy                                           # noqa: E402
from src.common.cumulants import aggregate_and_compute_cumulants, compute_local_raw_stats              # noqa: E402
from src.fedishc.core import hc, ishc, ishc_4th                                                        # noqa: E402
from src.fedrcd.core import fedrcd, fedrcd_exact, fedrcd_noniterative, ishc as t3_ols_server            # noqa: E402

OUT = "experiments/benchmark/results/ablation.csv"
Z = norm.ppf(0.975)


def stats(clients, order=4):
    return aggregate_and_compute_cumulants([compute_local_raw_stats(c, order=order) for c in clients])


def tau3(c3, c12, c21):
    T = np.abs(c3[:, None] * c12 - c21 * c12.T)
    np.fill_diagonal(T, 0)
    return T.sum(1)


def t3_alpha_tested(a, n):
    """FedISHC deflating only the variables that depend on the source."""
    c3, c12, c21, S = (np.array(a[k], float) for k in ("c3", "c12", "c21", "cov"))
    active, order = list(range(len(c3))), []
    while len(active) > 1:
        ix = np.ix_(active, active)
        s = active[int(tau3(c3[active], c12[ix], c21[ix]).argmin())]
        order.append(s)
        active.remove(s)
        j = np.array(active)
        jj = np.ix_(j, j)
        b = np.clip(c21[s, j] / c3[s], -10, 10) if abs(c3[s]) >= 1e-6 else np.zeros(len(j))
        b[np.sqrt(n) * np.abs(S[j, s]) <= Z * np.sqrt(np.abs(S[j, j] * S[s, s]))] = 0
        c3[j] -= b ** 3 * c3[s]
        c12[jj] -= np.outer(b, b ** 2) * c3[s]
        c21[jj] -= np.outer(b ** 2, b) * c3[s]
        S[jj] -= np.outer(S[j, s], S[j, s]) / S[s, s]
    return order + active


def t3_ols_clients(clients):
    X = [c.copy() for c in clients]
    active, order = list(range(X[0].shape[1])), []
    while len(active) > 1:
        a = stats(X, 3)
        s = int(tau3(*(np.array(a[k]) for k in ("c3", "c12", "c21"))).argmin())
        S = np.array(a["cov"])
        order.append(active[s])
        r = [i for i in range(len(active)) if i != s]
        X = [(x - np.outer(x[:, s], S[:, s] / S[s, s]))[:, r] for x in X]
        active = [active[i] for i in r]
    return order + active


def ablation(p, seeds):
    rows = []
    for dist in PGM_DISTS:
        for seed in seeds:
            raw, B, *_ = pgm_cell(p, 2000, 10, dist, 0.2, seed)
            for setting, c in (("raw", raw), ("std", standardise(raw))):
                a = stats(c)
                for name, o in {"t3 alpha server (FedISHC)": ishc(a)[0], "t3 alpha tested server": t3_alpha_tested(a, 2000),
                                "t3 OLS server": t3_ols_server(a)[0], "t3 OLS clients": t3_ols_clients(c),
                                "t4 none (FedRCD-NI)": fedrcd_noniterative(a)[0], "t4 alpha server (FedISHC-4)": ishc_4th(a)[0],
                                "t4 OLS server (FedRCD-Def)": fedrcd(a)[0], "t4 OLS clients (FedRCD-X)": fedrcd_exact(c)[0]}.items():
                    rows.append(dict(p=p, regime=regime(dist), dist=dist, seed=seed, setting=setting, method=name,
                                     anc_acc=ancestral_accuracy(B, list(map(int, o)))))
    return pd.DataFrame(rows)


def rows_split(p, seeds, K=10, n_k=200):
    """Number of runs in which each method returns the same order for the two splits of the rows."""
    same = {}
    for seed in seeds:
        X = np.vstack(pgm_cell(p, n_k * K, K, "mixed", 0.2, seed)[0])
        Y = X - X.mean(0)
        along = np.argsort(Y @ np.linalg.svd(Y, full_matrices=False)[2][0])
        parts = [[X[i] for i in np.array_split(o, K)] for o in (np.random.default_rng(seed).permutation(len(X)), along)]
        orders = []
        for c in parts:
            a = stats(c)
            orders.append({"FedHC": hc({k: a[k] for k in ("c3", "c12", "c21", "n")})[0], "FedISHC": ishc(a)[0], "FedISHC-4": ishc_4th(a)[0],
                           "FedRCD-NI": fedrcd_noniterative(a)[0], "FedRCD-Def": fedrcd(a)[0], "FedRCD-X": fedrcd_exact(c)[0]})
        for m in orders[0]:
            same[m] = same.get(m, 0) + (list(orders[0][m]) == list(orders[1][m]))
    return pd.Series(same)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=20)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rows", action="store_true")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    seeds = range(a.first, a.first + a.seeds)
    if a.rows:
        print(f"Same order in both splits, out of {len(seeds)} runs")
        print(rows_split(a.p, seeds).to_string())
    else:
        df = ablation(a.p, seeds)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        df.to_csv(a.out, index=False)
        print(df.pivot_table(index="method", columns=["setting", "regime"], values="anc_acc").round(3).to_string())
