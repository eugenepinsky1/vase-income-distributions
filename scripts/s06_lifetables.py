"""Case study: age at death in U.S. period life tables, 1900-2021, women and men
(Section 8.8, Figures 19-20, Table 5).

Outputs in results/:
  lifetable_estimator_errors.csv - % error of life expectancy from the deciles of age at death
  lifetable_descriptors.csv      - MAD and L-moment descriptors by sex and year (Section 5)
  amphora_lifetable_match.csv    - closest life-table year for each amphora (Figure 20)
"""
import numpy as np
import pandas as pd
from common import RESULTS, RULES, load_life_tables, life_quantile, load_profiles
from descriptors import descriptors

FOUR = list(RULES)


def main():
    L = load_life_tables()
    grid = np.linspace(0, 1, 11)
    rows, drows, LQ = [], [], {}
    pp = (np.arange(2000) + 0.5) / 2000
    for (sex, yr), g in L.groupby(["sex", "year"]):
        g = g.sort_values("x")
        l = g.l.values.astype(float)
        Q, mu = life_quantile(l)
        qs = Q(grid)
        r = dict(sex=sex, year=yr, e0=g.e.values[0], mu=mu, median=float(Q(.5)), q10=float(Q(.1)), max=float(Q(1.0)))
        p = np.linspace(0, 1, 200001)
        As = np.sort(Q(p))
        Lc = np.cumsum(As) / As.sum()
        r["gini"] = 1 - 2 * np.trapezoid(Lc, p)
        for nm, f in RULES.items():
            r[nm] = 100 * (np.sum(np.diff(grid) * np.array([f(qs[i], qs[i + 1]) for i in range(10)])) / mu - 1)
        r["simpson (deciles)"] = 100 * ((0.1 / 3) * (qs[0] + 4 * qs[1:-1:2].sum() + 2 * qs[2:-1:2].sum() + qs[-1]) / mu - 1)
        a0, am, a1, q25, q75 = (float(Q(v)) for v in (0, .5, 1, .25, .75))
        r["prismoidal (min,med,max)"] = 100 * ((a0 + 4 * am + a1) / 6 / mu - 1)
        r["simpson (quartiles)"] = 100 * ((a0 + 4 * q25 + 2 * am + 4 * q75 + a1) / 12 / mu - 1)
        r["2/3 max"] = 100 * (2 / 3 * a1 / mu - 1)
        rows.append(r)
        drows.append(dict(sex=sex, year=yr, **descriptors(Q)))
        LQ[(sex, yr)] = Q(pp)
    E = pd.DataFrame(rows)
    E["best4"] = E[FOUR].abs().idxmin(axis=1)
    E.to_csv(RESULTS / "lifetable_estimator_errors.csv", index=False, float_format="%.6f")
    D = pd.DataFrame(drows).merge(E[["sex", "year", "best4"]], on=["sex", "year"])
    D.to_csv(RESULTS / "lifetable_descriptors.csv", index=False, float_format="%.6f")

    print("max |e0 - model mean| (years): %.3f" % (E.e0 - E.mu).abs().max())
    print("median > mean in all tables:", bool(((E["median"] - E.mu) > 0).all()))
    for s in "FM":
        e = E[E.sex == s].set_index("year")
        print(s, "Gini 1900 %.3f, 2021 %.3f" % (e.gini[1900], e.gini[2021]))
        for per, m in (("1900-1939", e.index < 1940), ("1940-1979", (e.index >= 1940) & (e.index < 1980)), ("1980-2021", e.index >= 1980)):
            print("  ", per, "mean |err| %:", e[m][FOUR + ["simpson (deciles)"]].abs().mean().round(2).to_dict())
        runs, prev = [], None
        for y, v in e.best4.items():
            if v != prev:
                runs.append([v, y, y])
                prev = v
            else:
                runs[-1][2] = y
        print("   best two-point rule by period:", [(v, a, b) for v, a, b in runs])

    # closest life-table year for each amphora (quantile functions scaled to the same mean)
    gini = lambda q: np.mean(q * (2 * pp - 1)) / np.mean(q)
    out = []
    for n, (y, x) in load_profiles().items():
        yy = np.linspace(y.min(), y.max(), 200001)
        q = np.quantile(np.pi * np.interp(yy, y, x) ** 2, pp)
        qa = q / q.mean()
        for s in "FM":
            dist = {yr: np.mean(np.abs(qa - ql / ql.mean())) for (ss, yr), ql in LQ.items() if ss == s}
            yb = min(dist, key=dist.get)
            out.append(dict(vase=n, sex=s, best_year=yb, distance=dist[yb], gini_amphora=gini(q)))
    Mt = pd.DataFrame(out).pivot(index="vase", columns="sex", values=["best_year", "distance"])
    Mt.columns = [f"{a}_{b}" for a, b in Mt.columns]
    Mt.to_csv(RESULTS / "amphora_lifetable_match.csv", float_format="%.4f")
    print("closest years, women: %d-%d; men: %d-%d; amphora #7: women %d, men %d"
          % (Mt.best_year_F.min(), Mt.best_year_F.max(), Mt.best_year_M.min(), Mt.best_year_M.max(),
             Mt.loc[7, "best_year_F"], Mt.loc[7, "best_year_M"]))


if __name__ == "__main__":
    main()
