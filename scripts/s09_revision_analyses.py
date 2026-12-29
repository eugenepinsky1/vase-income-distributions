"""Analyses added in the revision (Section 7): exact-quantile benchmarks, tax-data diagnostics,
life tables with observed extreme deciles, and wages with one tail assumption varied at a time.

Outputs in results/:
  revision_exact_quantiles.csv   error (%) of every method, 12 laws x 3 grids, exact quantiles (Section 7.4)
  revision_irs_benchmarks.csv    error (%) of the mean AGI by year and grid, all methods (Table 6, Table A6)
  revision_irs_top_shares.csv    estimated vs true shares of AGI above $200k, $1M, $10M (Section 7.6)
  revision_irs_threshold.csv     cap started at $1M, $2M, $5M, $10M: fitted index and errors (Section 7.6)
  revision_irs_alpha.csv         Pareto index from each pair of top edges, by year (Section 7.6)
  revision_irs_noAGI.csv         returns with no positive AGI, by year (Section 7.6, Table A6)
  revision_irs_local_index.csv   local Pareto index of every bracket and year (Figure 8b)
  revision_lifetable_middle80.csv  rules on the middle 80% with observed extreme deciles (Section 7.7)
  revision_oews_tails.csv        wages: tails varied one at a time; MQD fits (Section 7.8, Table 7)
"""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import gamma as Gm
import common as C
import revision_tools as RT
import s07_oews as O7
from common import RESULTS

warnings.filterwarnings("ignore")
PHI = RT.PHI
COARSE = {1, 10000, 20000, 30000, 50000, 100000, 200000, 500000, 1000000, 2000000, 5000000, 10000000}


def make_laws():
    L = {}
    for lab, a in (("Pareto 1.2", 1.2), ("Pareto sqrt2", 2 ** 0.5), ("Pareto phi", PHI), ("Pareto sqrt3", 3 ** 0.5),
                   ("Pareto 2", 2.0), ("Pareto 2.5", 2.5), ("Pareto 3", 3.0)):
        L[lab] = (lambda p, a=a: (1 - np.asarray(p)) ** (-1 / a), a / (a - 1))
    for s in (0.5, 0.7, 1.0):
        L[f"lognormal {s}"] = (lambda p, s=s: np.where(np.asarray(p) <= 0, 0.0, np.exp(s * norm.ppf(np.clip(p, 1e-300, 1)))),
                               np.exp(s * s / 2))
    aD, pD = 3.5, 0.6
    L["Dagum 3.5,0.6"] = (lambda p: np.where(np.asarray(p) <= 0, 0.0, (np.clip(p, 1e-300, 1) ** (-1 / pD) - 1) ** (-1 / aD)),
                          Gm(pD + 1 / aD) * Gm(1 - 1 / aD) / Gm(pD))
    aS, qS = 2.8, 1.7
    L["Singh-Maddala 2.8,1.7"] = (lambda p: ((1 - np.asarray(p)) ** (-1 / qS) - 1) ** (1 / aS),
                                  np.exp(RT.betaln(1 + 1 / aS, qS - 1 / aS) - RT.betaln(1, qS)))
    return L


GRIDS = {"deciles+99": np.r_[np.arange(0, 1, 0.1), 0.99], "quintiles+99": np.r_[0, .2, .4, .6, .8, .99],
         "quintiles": np.r_[0, .2, .4, .6, .8]}


def exact_quantiles():
    rows = []
    for lab, (Q, mu) in make_laws().items():
        for g, ps in GRIDS.items():
            qs = np.array(Q(ps), float)
            e = RT.all_estimates(ps, qs)
            sel, med = RT.selected_rule(ps, qs)
            rows.append(dict(law=lab, grid=g, alpha_top=RT.alpha_top(ps, qs), chosen=sel, median_local_index=med,
                             **{k: 100 * (v / mu - 1) for k, v in e.items()}))
    EX = pd.DataFrame(rows)
    EX.to_csv(RESULTS / "revision_exact_quantiles.csv", index=False, float_format="%.4f")
    M = [m for m in RT.ALL_METHODS]
    for g in GRIDS:
        print(g, "median |err|:", EX[EX.grid == g][M].abs().median().round(2).to_dict())


FN = {"midpoint": RT.A_, "frustum": RT.He_, "log-mean": RT.L_, "harmonic": RT.H_}


def bracket_est(ps, qs, rule):
    return np.array([(ps[i + 1] - ps[i]) * (RT.pareto_seg_mean(ps[i], ps[i + 1], qs[i], qs[i + 1]) if rule == "Pareto"
                                            else FN[rule](qs[i], qs[i + 1])) for i in range(len(ps) - 1)])


def irs():
    B = pd.read_csv(RESULTS / "irs_table11_brackets_2008_2023.csv")
    rules = ["midpoint", "frustum", "log-mean", "harmonic", "Pareto"]
    SH, TH, AL, NG, BE, LI = [], [], [], [], [], []
    for yr, g0 in B.groupby("year"):
        neg = g0[g0.lo < 1]; g = g0[g0.lo >= 1].sort_values("lo")
        N = g.n.sum(); tot = g.agi.sum(); mu = tot / N
        NG.append(dict(year=yr, share_returns_noAGI=100 * neg.n.sum() / g0.n.sum(),
                       noAGI_total_pct_of_positive=100 * neg.agi.sum() / tot, mean_all=g0.agi.sum() / g0.n.sum(), mean_pos=mu))
        ps = np.r_[0, np.cumsum(g.n.values)[:-1]] / N; qs = g.lo.values.astype(float); agi = g.agi.values
        for i in range(len(qs) - 1):
            LI.append(dict(year=yr, lo=qs[i], hi=qs[i + 1], alpha=RT.local_index(ps[i], ps[i + 1], qs[i], qs[i + 1]),
                           actual_mean=agi[i] / g.n.values[i]))
        for rule in rules:
            est_inc = np.r_[bracket_est(ps, qs, rule), RT.cap_mean(ps, qs)] * N
            T = est_inc.sum()
            for thr in (200000, 1000000, 10000000):
                k = np.searchsorted(qs, thr)
                SH.append(dict(year=yr, rule=rule, threshold=thr, true_share=100 * agi[k:].sum() / tot,
                               est_share=100 * est_inc[k:].sum() / T))
        for u in (1000000, 2000000, 5000000, 10000000):
            k = int(np.searchsorted(qs, u)); ps_u, qs_u = ps[:k + 1], qs[:k + 1]
            al = RT.alpha_top(ps_u, qs_u); cap = RT.cap_mean(ps_u, qs_u)
            for rule in ("harmonic", "Pareto"):
                body = bracket_est(ps_u, qs_u, rule).sum()
                TH.append(dict(year=yr, u=u, rule=rule, alpha=al, err_mean=100 * ((body + cap) / mu - 1),
                               cap_err_pct_total=100 * (cap * N - agi[k:].sum()) / tot, true_share_above=100 * agi[k:].sum() / tot))
        for i in range(len(qs) - 1):
            if qs[i] >= 200000:
                AL.append(dict(year=yr, lo=qs[i], hi=qs[i + 1], alpha=RT.local_index(ps[i], ps[i + 1], qs[i], qs[i + 1])))
        m = (agi[-1] / g.n.values[-1]) / qs[-1]
        AL.append(dict(year=yr, lo=qs[-1], hi=np.inf, alpha=m / (m - 1)))
        for grid, mask in (("full", np.ones(len(qs), bool)), ("coarse", np.isin(qs, list(COARSE)))):
            e = RT.all_estimates(ps[mask], qs[mask]); sel, med = RT.selected_rule(ps[mask], qs[mask])
            BE.append(dict(year=yr, grid=grid, chosen=sel, median_local_index=med, **{k: 100 * (v / mu - 1) for k, v in e.items()}))
    for name, rows in (("top_shares", SH), ("threshold", TH), ("alpha", AL), ("noAGI", NG), ("benchmarks", BE), ("local_index", LI)):
        pd.DataFrame(rows).to_csv(RESULTS / f"revision_irs_{name}.csv", index=False, float_format="%.4f")
    BE = pd.DataFrame(BE)
    for gr in ("full", "coarse"):
        print("IRS", gr, "mean |err|:", BE[BE.grid == gr][RT.ALL_METHODS].abs().mean().round(2).to_dict())


def lifetables():
    LT = C.load_life_tables()
    grid = np.linspace(0, 1, 11); pfine = np.linspace(0, 1, 200001); rows = []
    for (sex, yr), g in LT.groupby(["sex", "year"]):
        g = g.sort_values("x"); Q, mu = C.life_quantile(g.l.values.astype(float))
        qs = Q(grid); qf = Q(pfine)
        lo_true = np.trapezoid(qf[pfine <= 0.1], pfine[pfine <= 0.1]); hi_true = np.trapezoid(qf[pfine >= 0.9], pfine[pfine >= 0.9])
        r = dict(sex=sex, year=yr, mu=mu, bottom_decile_mean=lo_true / 0.1, top_decile_mean=hi_true / 0.1)
        for nm, f in C.RULES.items():
            full = np.sum([0.1 * f(qs[i], qs[i + 1]) for i in range(10)])
            mid = np.sum([0.1 * f(qs[i], qs[i + 1]) for i in range(1, 9)])
            r[nm + "_full"] = 100 * (full / mu - 1)
            r[nm + "_middle80"] = 100 * ((lo_true + hi_true + mid) / mu - 1)
            r[nm + "_bottom_err_pct_total"] = 100 * (0.1 * f(qs[0], qs[1]) - lo_true) / mu
            r[nm + "_top_err_pct_total"] = 100 * (0.1 * f(qs[9], qs[10]) - hi_true) / mu
        rows.append(r)
    LM = pd.DataFrame(rows); LM.to_csv(RESULTS / "revision_lifetable_middle80.csv", index=False, float_format="%.4f")
    LM["period"] = pd.cut(LM.year, [1899, 1939, 1979, 2021], labels=["1900-1939", "1940-1979", "1980-2021"])
    print(LM.groupby(["sex", "period"], observed=True)[[f"{r}_middle80" for r in C.RULES]].apply(lambda d: d.abs().mean()).round(2))


def oews():
    det = O7.load(); z = norm.ppf; P5 = O7.P5

    def lower(q, mode):
        if mode == "lognormal":
            s = np.log(q[1] / q[0]) / (z(.25) - z(.1)); m = np.log(q[0]) - s * z(.1)
            return np.exp(m + s ** 2 / 2) * norm.cdf(z(.1) - s)
        q0 = max(O7.MINW, q[0] - (q[1] - q[0]) * (0.10 / 0.15)); return 0.10 * (q0 + q[0]) / 2

    def upper(q, mode):
        if mode == "lognormal":
            s = np.log(q[4] / q[3]) / (z(.9) - z(.75)); m = np.log(q[4]) - s * z(.9)
            return np.exp(m + s ** 2 / 2) * norm.cdf(s - z(.9))
        al = np.log(0.25 / 0.10) / np.log(q[4] / q[3]); return 0.10 * al / (al - 1) * q[4] if al > 1 else np.nan

    rows = []
    for _, r in det.iterrows():
        q = r[O7.PCT].values.astype(float); mu = r.H_MEAN
        d = dict(occ=r.OCC_CODE, emp=r.TOT_EMP, spread=q[4] / q[0])
        for lo_m in ("lognormal", "linear"):
            for up_m in ("lognormal", "Pareto"):
                b, t = lower(q, lo_m), upper(q, up_m)
                for nm, fn in FN.items():
                    d[f"{nm}|{lo_m}|{up_m}"] = 100 * ((b + t + sum((P5[i + 1] - P5[i]) * fn(q[i], q[i + 1]) for i in range(4))) / mu - 1)
                d[f"Pareto|{lo_m}|{up_m}"] = 100 * ((b + t + sum((P5[i + 1] - P5[i]) * RT.pareto_seg_mean(P5[i], P5[i + 1], q[i], q[i + 1])
                                                               for i in range(4))) / mu - 1)
        for fam in ("lognormal", "Singh-Maddala", "Dagum"):
            m_, _ = RT.mqd_fit(P5, q, fam); d[f"MQD {fam}"] = 100 * (m_ / mu - 1)
        rows.append(d)
    OW = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    OW.to_csv(RESULTS / "revision_oews_tails.csv", index=False, float_format="%.4f")
    for lo_m in ("lognormal", "linear"):
        for up_m in ("lognormal", "Pareto"):
            cols = [f"{x}|{lo_m}|{up_m}" for x in ("midpoint", "frustum", "log-mean", "harmonic", "Pareto")]
            print("OEWS", lo_m, up_m, "median |err|:", OW[cols].abs().median().round(2).tolist())


def main():
    exact_quantiles()
    irs()
    lifetables()
    oews()


if __name__ == "__main__":
    main()
