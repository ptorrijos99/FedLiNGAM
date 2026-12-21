"""Vertical and hybrid partitions: the aggregated cumulants against the centralised ones.

Each client holds p_k of the p variables, drawn at random until every pair of
variables is held together by at least one client (`vertical_partition`). In the
vertical split every client holds all the rows; in the hybrid split the rows are
divided into two groups, each with its own vertical split of K clients. The server
aggregates the partial moment sums (`aggregate_partial`) and the result is compared
with the cumulants of the pooled data. The coverage report also counts the pairs held
by a single client, whose moments the aggregate reveals exactly.

Usage: python experiments/deployment/partitions.py [--seeds 5]
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from experiments.deployment.common import PGMSyntheticDataGenerator   # noqa: E402
from src.common.cumulants import (                                    # noqa: E402
    aggregate_and_compute_cumulants, compute_local_raw_stats,
)
from src.common.cumulants_partial import (                            # noqa: E402
    aggregate_partial, compute_local_raw_stats_partial, coverage_report, vertical_partition,
)

OUT = "experiments/deployment/results/partitions.csv"
P = 20
N = 2000
CONFIGS = [(4, 120), (6, 60), (8, 40), (10, 30), (14, 20)]   # (variables per client, clients)
KEYS = ["cov", "c3", "c12", "c21", "c4", "c13", "c31", "c22"]


def max_rel_error(ref, got):
    return max(np.max(np.abs(np.asarray(ref[k], float) - np.asarray(got[k], float)))
               / max(np.max(np.abs(np.asarray(ref[k], float))), 1e-12) for k in KEYS)


def run(seed, mode, p_k, K):
    X, _, _ = PGMSyntheticDataGenerator(seed=seed).generate(
        n_samples=N, p=P, graph_density=0.2, dist_type="mixed")
    rng = np.random.default_rng(seed)
    ref = aggregate_and_compute_cumulants([compute_local_raw_stats(X, order=4)])
    groups = [X] if mode == "vertical" else np.array_split(X[rng.permutation(N)], 2)
    parts = []
    for g, rows in enumerate(groups):
        for s in vertical_partition(P, K, p_k, rng):
            parts.append(compute_local_raw_stats_partial(rows[:, s], s, P, order=4, group=g))
    got = aggregate_partial(parts, P)
    cov = coverage_report(parts, P)
    return dict(seed=seed, mode=mode, p_k=p_k, K=K, clients=len(parts),
                max_rel_err=max_rel_error(ref, got), fully_covered=cov["fully_covered"],
                singly_covered=cov["n_singly_covered"], frac_singly=cov["frac_singly_covered"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    rows = [run(seed, mode, p_k, K) for mode in ("vertical", "hybrid")
            for p_k, K in CONFIGS for seed in range(args.seeds)]
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_csv(OUT, index=False)
    print(d.groupby(["mode", "p_k", "K"])[["max_rel_err", "singly_covered", "frac_singly"]]
          .agg({"max_rel_err": "max", "singly_covered": "mean", "frac_singly": "mean"}).to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()
