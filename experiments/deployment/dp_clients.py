"""
Differential privacy against the server itself.

dp_one_round.py adds the Gaussian noise once to the aggregated sums, which protects the released
model but not the clients from an honest-but-curious server. Here every client clips its
standardised data and adds noise to each distinct sum before it sends anything, in two versions:

  client   every client adds the whole noise, so the aggregate carries K times its variance;
  shared   every client adds 1/K of the variance and secure aggregation shows the server the total.

The references without noise are `clip` (clipping alone) and `none` (neither). The sum of the
client noises is drawn at once, since it is Gaussian with the added variance. A second part measures
what the subtraction attack recovers about a departing client under its own full noise: the
per-variable mean (in standard deviations) and variance (relative error).

Record-level privacy bounds what any single observation changes. It does not bound the client's
aggregate profile, which is an average over its records.

Usage:  python experiments/deployment/dp_clients.py [--first 0] [--seeds 20]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.deployment.common import ancestral_accuracy, PGMSyntheticDataGenerator   # noqa: E402
from experiments.deployment.cohorts import moments_of                     # noqa: E402
from src.common import dp                                                 # noqa: E402
from src.common.cumulants import aggregate_and_compute_cumulants          # noqa: E402
from src.common.metrics import compute_tau_matrix_4th_stats               # noqa: E402
from src.fedrcd.core import fedrcd_noniterative, fedrcd                    # noqa: E402
from src.fedishc.core import hc as fedhc_solver                           # noqa: E402

OUT = "experiments/deployment/results/dp_clients.csv"
EPS_GRID = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
DELTA, CLIP = 1e-5, 4.0


def raw_stats(X, order=4):
    """The sums of compute_local_raw_stats, by matrix products."""
    X2 = X * X
    X3 = X2 * X
    off = 1.0 - np.eye(X.shape[1])
    s = dict(n=len(X), sum_x=X.sum(0), sum_xx=X.T @ X, sum_x3=X3.sum(0), sum_x1y2=(X.T @ X2) * off)
    s["sum_x2y1"] = s["sum_x1y2"].T
    if order == 4:
        s.update(sum_x4=(X2 * X2).sum(0), sum_x1y3=(X.T @ X3) * off, sum_x2y2=(X2.T @ X2) * off)
        s["sum_x3y1"] = s["sum_x1y3"].T
    return s


def sigma(eps, p, order, factor, rounds=1):
    if not np.isfinite(eps):
        return 0.0
    return factor * dp.gaussian_sigma(dp.moment_sensitivity(p, CLIP, order), dp.rho_from_eps_delta(eps, DELTA) / rounds)


def fedrcdx(X, eps, factor, rng, clip):
    """FedRCD-X with noise in every round, zCDP-composed over p - 1 rounds."""
    p = X.shape[1]
    active, order = list(range(p)), []
    while len(active) > 1:
        m = len(active)
        a = aggregate_and_compute_cumulants([dp.privatise_moment_stats(raw_stats(X), sigma(eps, m, 4, factor, p - 1), rng)])
        tau = compute_tau_matrix_4th_stats(*[np.array(a[k]) for k in ("c4", "c13", "c31", "c22")], list(range(m)))
        s = int(np.argmin(tau.sum(1)))
        order.append(active[s])
        S = np.array(a["cov"], float)
        b = S[:, s] / max(float(S[s, s]), 1e-12)
        r = [j for j in range(m) if j != s]
        X = X[:, r] - np.outer(X[:, s], b[r])
        if clip:                      # the residuals can leave [-C, C], and the sensitivity must hold in every round
            X = np.clip(X, -CLIP, CLIP)
        active = [active[j] for j in r]
    return order + active


def accuracy(seed, p=20, n=2000, K=10):
    X, B, _ = PGMSyntheticDataGenerator(seed=seed).generate(n_samples=n * K, p=p, graph_density=0.2, dist_type="mixed")
    Z = (X - X.mean(0)) / X.std(0)
    kw = dict(adaptive=False, use_lasso=True, lmbda_type="fixed")
    rows = []
    for arm in ("none", "clip", "client", "shared"):
        factor = np.sqrt(K) if arm == "client" else 1.0
        Y = Z if arm == "none" else np.clip(Z, -CLIP, CLIP)
        for eps in EPS_GRID if arm in ("client", "shared") else (np.inf,):
            rng = np.random.default_rng(90_000 + seed)
            a4, a3 = (aggregate_and_compute_cumulants([dp.privatise_moment_stats(raw_stats(Y, o), sigma(eps, p, o, factor), rng)])
                      for o in (4, 3))
            for m, o in (("FedRCD-NI", fedrcd_noniterative(a4, **kw)[0]), ("FedRCD-Def", fedrcd(a4, **kw)[0]),
                         ("FedHC", fedhc_solver({k: a3[k] for k in ("c3", "c12", "c21", "n")})[0]),
                         ("FedRCD-X", fedrcdx(Y, eps, factor, rng, arm != "none"))):
                rows.append(dict(arm=arm, eps=eps, seed=seed, method=m, AncAcc=ancestral_accuracy(B, o)))
    return rows


def attack(seed, p=20, n=20_000, K=10):
    """Error of the departing client's mean and variance under its own full noise."""
    X, _, _ = PGMSyntheticDataGenerator(seed=seed).generate(n_samples=n, p=p, graph_density=0.2, dist_type="mixed")
    c = X[np.array_split(np.random.default_rng(20_000 + seed).permutation(n), K)[0]]
    true, mu, sd = moments_of(c), X.mean(0), X.std(0)
    rows = []
    for eps in EPS_GRID:
        s = dp.privatise_moment_stats(raw_stats(np.clip((c - mu) / sd, -CLIP, CLIP)), sigma(eps, p, 4, 1.0),
                                      np.random.default_rng(70_000 + seed))
        m1 = s["sum_x"] / s["n"]
        mean, var = mu + sd * m1, sd ** 2 * (np.diag(s["sum_xx"]) / s["n"] - m1 ** 2)
        rows.append(dict(arm="attack", eps=eps, seed=seed, mean_sd=np.median(abs(mean - true["mean"]) / np.sqrt(true["var"])),
                         var_rel=np.median(abs(var - true["var"]) / true["var"])))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    seeds = range(a.first, a.first + a.seeds)
    df = pd.DataFrame([r for s in seeds for r in accuracy(s)] + [r for s in seeds if s < 15 for r in attack(s)])
    df.to_csv(a.out, index=False)
    print(df[df.arm != "attack"].pivot_table(index=["arm", "method"], columns="eps", values="AncAcc").round(3).to_string())
    print(df[df.arm == "attack"].groupby("eps")[["mean_sd", "var_rel"]].mean().round(2).T.to_string())
