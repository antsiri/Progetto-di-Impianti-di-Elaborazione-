"""
Goodness-of-fit of the context-switch distribution with a parametric bootstrap.

The one-sample Kolmogorov-Smirnov p-value is too optimistic when the
parameters of the theoretical distribution are estimated from the same data
(this is why the Lilliefors correction exists for the normal). The parametric
bootstrap gives a correct p-value: draw B samples from the fitted model, refit
the model on each sample, compute its KS distance and count how often it is
at least as large as the observed one.

Usage (from the project folder):
    python Analysis/gof_bootstrap.py [report_LL_real.txt] [B]
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

COLUMNS = "r b swpd free buff cache si so bi bo in cs us sy id wa st".split()
CANDIDATES = {"Gamma": stats.gamma, "Normale": stats.norm,
              "Lognormale": stats.lognorm, "Esponenziale": stats.expon}


def load_cs(path):
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=COLUMNS)
    return df.apply(pd.to_numeric, errors="coerce").dropna()["cs"].to_numpy(float)


def ks_distance(x, dist, params):
    return stats.kstest(x, lambda v: dist.cdf(v, *params)).statistic


def bootstrap_p(x, dist, n_boot, seed=0):
    params = dist.fit(x)
    d_obs = ks_distance(x, dist, params)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_boot):
        sample = dist.rvs(*params, size=len(x), random_state=rng)
        exceed += ks_distance(sample, dist, dist.fit(sample)) >= d_obs
    # (exceed + 1) / (B + 1): never reports exactly zero
    return d_obs, (exceed + 1) / (n_boot + 1)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "report_LL_real.txt"
    n_boot = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    cs = load_cs(path)
    print(f"N = {len(cs)}, B = {n_boot}")
    print(f"{'Modello':<13}{'D':>9}{'p KS classico':>16}{'p bootstrap':>14}")
    for name, dist in CANDIDATES.items():
        params = dist.fit(cs)
        d, p_classic = stats.kstest(cs, lambda v: dist.cdf(v, *params))
        _, p_boot = bootstrap_p(cs, dist, n_boot)
        print(f"{name:<13}{d:>9.5f}{p_classic:>16.4g}{p_boot:>14.4f}")


if __name__ == "__main__":
    main()
