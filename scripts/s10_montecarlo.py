"""Monte Carlo study of the quick estimators and benchmarks with sampling error (Section 7.4, Table 5).

For each income law, sample size and reporting scheme, draw a sample, compute the
published-style summary (sample quantiles at fixed ranks, or sample shares below fixed
income thresholds), apply every estimator to that summary, and record the percentage
error of the estimated mean against the true population mean.

Reporting schemes
  deciles+99   : sample incomes at ranks 0.1, ..., 0.9, 0.99 (equal spacing plus the top)
  quintiles+99 : sample incomes at ranks 0.2, 0.4, 0.6, 0.8, 0.99 (coarse)
  thresholds   : fixed income thresholds at the true quantiles of ranks
                 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99, 0.995, with the sample
                 share of incomes below each (unequal brackets, as in tax tables)
The lowest income is the known lower end of the support (0, or x_m for Pareto laws).

Output: results/revision_montecarlo.csv (one row per replicate) and
        results/revision_montecarlo_summary.csv (bias, RMSE, failures).
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import gamma as Gm, betaln
from common import RESULTS
import revision_tools as RT

PHI = RT.PHI
SIZES = (1000, 10000, 100000)
REPS = next((int(a) for a in sys.argv[1:] if a.isdigit()), 200)   # replicates per cell; the paper uses 200
THR_RANKS = np.array([.05, .15, .30, .50, .70, .85, .95, .99, .995])


def laws():
    L = {}
    for lab, a in (("Pareto 1.2", 1.2), ("Pareto phi", PHI), ("Pareto 2", 2.0), ("Pareto 3", 3.0)):
        L[lab] = dict(Q=lambda p, a=a: (1 - np.asarray(p, float)) ** (-1 / a), mean=a / (a - 1), lo=1.0,
                      draw=lambda n, rng, a=a: (1 - rng.random(n)) ** (-1 / a))
    for s in (0.5, 0.7, 1.0):
        L[f"lognormal {s}"] = dict(Q=lambda p, s=s: np.exp(s * norm.ppf(np.clip(p, 1e-300, 1))), mean=np.exp(s * s / 2), lo=0.0,
                                   draw=lambda n, rng, s=s: np.exp(s * rng.standard_normal(n)))
    aD, pD = 3.5, 0.6
    L["Dagum 3.5,0.6"] = dict(Q=lambda p: (np.clip(p, 1e-300, 1) ** (-1 / pD) - 1) ** (-1 / aD),
                              mean=Gm(pD + 1 / aD) * Gm(1 - 1 / aD) / Gm(pD), lo=0.0,
                              draw=lambda n, rng: (rng.random(n) ** (-1 / pD) - 1) ** (-1 / aD))
    aS, qS = 2.8, 1.7
    L["Singh-Maddala 2.8,1.7"] = dict(Q=lambda p: ((1 - np.asarray(p, float)) ** (-1 / qS) - 1) ** (1 / aS),
                                      mean=np.exp(betaln(1 + 1 / aS, qS - 1 / aS) - betaln(1, qS)), lo=0.0,
                                      draw=lambda n, rng: ((1 - rng.random(n)) ** (-1 / qS) - 1) ** (1 / aS))
    # zero incomes: 10% of the population has no income, the rest lognormal(0, 0.7)
    L["lognormal 0.7, 10% zeros"] = dict(Q=None, mean=0.9 * np.exp(0.7 ** 2 / 2), lo=0.0,
                                         draw=lambda n, rng: np.where(rng.random(n) < 0.1, 0.0, np.exp(0.7 * rng.standard_normal(n))))
    return L


LAWS = laws()


def summary(x, scheme, law):
    lo = law["lo"]
    if scheme == "deciles+99":
        ps = np.r_[np.arange(0.1, 1, 0.1), 0.99]
    elif scheme == "quintiles+99":
        ps = np.r_[0.2, 0.4, 0.6, 0.8, 0.99]
    else:
        if law["Q"] is None:     # zero-inflated lognormal: thresholds from a large reference sample
            ref = law["draw"](2_000_000, np.random.default_rng(12345))
            thr = np.quantile(ref, THR_RANKS)
        else:
            thr = law["Q"](THR_RANKS)
        ps = np.searchsorted(np.sort(x), thr, side="left") / len(x)
        keep = np.r_[True, np.diff(ps) > 0] & (ps > 0) & (ps < 1)
        return np.r_[0.0, ps[keep]], np.r_[lo, thr[keep]]
    qs = np.quantile(x, ps)
    return np.r_[0.0, ps], np.r_[lo, qs]


def task(args):
    lab, n, scheme, seed = args
    law = LAWS[lab]
    rng = np.random.default_rng(seed)
    x = law["draw"](n, rng)
    ps, qs = summary(x, scheme, law)
    try:
        est = RT.all_estimates(ps, qs)
    except Exception:
        est = {m: np.nan for m in RT.ALL_METHODS}
    mu = law["mean"]
    return dict(law=lab, n=n, scheme=scheme, seed=seed, alpha_top=RT.alpha_top(ps, qs),
                **{m: 100 * (v / mu - 1) for m, v in est.items()})


def main():
    jobs = [(lab, n, sc, 1_000_000 * i + 1000 * j + r)
            for i, lab in enumerate(LAWS) for j, n in enumerate(SIZES)
            for sc in ("deciles+99", "quintiles+99", "thresholds") for r in range(REPS)]
    with Pool(2) as pool:
        rows = pool.map(task, jobs, chunksize=20)
    D = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    D.to_csv(RESULTS / "revision_montecarlo.csv", index=False, float_format="%.5f")
    out = []
    for (lab, n, sc), g in D.groupby(["law", "n", "scheme"]):
        for m in RT.ALL_METHODS:
            v = g[m]
            ok = v.notna() & (v.abs() < 1000)
            out.append(dict(law=lab, n=n, scheme=sc, method=m, bias=v[ok].mean(), rmse=np.sqrt((v[ok] ** 2).mean()),
                            mad=v[ok].abs().median(), failures=int((~ok).sum()), reps=len(v)))
    S = pd.DataFrame(out)
    S.to_csv(RESULTS / "revision_montecarlo_summary.csv", index=False, float_format="%.4f")
    print(S.groupby(["scheme", "n", "method"]).rmse.median().unstack("method").round(2).to_string())


if __name__ == "__main__":
    main()
