"""Bracket-wise rule in the Monte Carlo study (Section 7.4): the same samples as s10
(same laws, sizes, schemes and seeds), with the bracket-wise rule added.

Output: results/revision_montecarlo_bracketwise.csv (one row per replicate) and
        results/revision_montecarlo_bracketwise_summary.csv
"""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from common import RESULTS
import revision_tools as RT
import s10_montecarlo as MC


def task(args):
    lab, n, scheme, seed = args
    law = MC.LAWS[lab]
    rng = np.random.default_rng(seed)
    x = law["draw"](n, rng)
    ps, qs = MC.summary(x, scheme, law)
    try:
        v = RT.bracketwise_estimate(ps, qs)
    except Exception:
        v = np.nan
    return dict(law=lab, n=n, scheme=scheme, seed=seed, **{"bracket-wise": 100 * (v / law["mean"] - 1)})


def main():
    reps = next((int(a) for a in sys.argv[1:] if a.isdigit()), 200)
    jobs = [(lab, n, sc, 1_000_000 * i + 1000 * j + r)
            for i, lab in enumerate(MC.LAWS) for j, n in enumerate(MC.SIZES)
            for sc in ("deciles+99", "quintiles+99", "thresholds") for r in range(reps)]
    with Pool(2) as pool:
        rows = pool.map(task, jobs, chunksize=50)
    D = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    D.to_csv(RESULTS / "revision_montecarlo_bracketwise.csv", index=False, float_format="%.5f")
    out = []
    for (lab, n, sc), g in D.groupby(["law", "n", "scheme"]):
        v = g["bracket-wise"]; ok = v.notna() & (v.abs() < 1000)
        out.append(dict(law=lab, n=n, scheme=sc, method="bracket-wise", bias=v[ok].mean(), rmse=np.sqrt((v[ok] ** 2).mean()),
                        mad=v[ok].abs().median(), failures=int((~ok).sum()), reps=len(v)))
    pd.DataFrame(out).to_csv(RESULTS / "revision_montecarlo_bracketwise_summary.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
