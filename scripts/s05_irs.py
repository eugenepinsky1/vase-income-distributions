"""Case study: U.S. individual income tax returns, IRS SOI Table 1.1, tax years 2008-2023
(Section 8.7, Figure 18).

Mean AGI estimated from the bracket edges alone: each body rule within brackets plus a
Pareto cap above $10 million with index fitted to the last two edges.

Outputs in results/:
  irs_table11_brackets_2008_2023.csv  - brackets parsed from the 16 Excel files
  irs_estimator_errors.csv            - % error of the mean, full and coarse grids
  irs_bracket_means.csv               - per-bracket actual and estimated means
  irs_body_cap_decomposition.csv      - body and cap errors as % of the total
  irs_descriptors.csv                 - MAD and L-moment descriptors by year (Section 5)
"""
import re
import numpy as np
import pandas as pd
from common import RAW, RESULTS, A_, He_, H_, pareto_seg_mean
from descriptors import descriptors

Lm = lambda a, b: (b - a) / np.log(b / a)
COARSE = {1, 10000, 20000, 30000, 50000, 100000, 200000, 500000, 1000000, 2000000, 5000000, 10000000}


def money(s):
    return float(s.replace("$", "").replace(",", ""))


def parse():
    rows = []
    for f in sorted((RAW / "irs").glob("*in11si.xls")):
        df = pd.read_excel(f, header=None)
        yr = int(re.search(r"Tax Year (\d{4})", str(df.iloc[0, 0]).replace("\n", " ")).group(1))
        c0 = df[0].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
        itot = c0[c0.str.match(r"^All returns")].index[0]
        iacc = c0[c0.str.startswith("Accumulated")].index[0]
        for i in range(itot + 1, iacc):
            lab = c0[i]
            if lab in ("nan", ""):
                continue
            n = float(df.iloc[i, 1])
            agi = float(df.iloc[i, 3]) * 1000
            if lab.startswith("No adjusted"):
                lo, hi = -np.inf, 1
            elif "or more" in lab:
                lo, hi = money(lab.split(" or more")[0]), np.inf
            else:
                a, b = lab.split(" under ")
                lo, hi = money(a), money(b)
            rows.append(dict(year=yr, label=lab, lo=lo, hi=hi, n=n, agi=agi))
    return pd.DataFrame(rows)


def estimate(ps, qs):
    al = np.log((1 - ps[-2]) / (1 - ps[-1])) / np.log(qs[-1] / qs[-2])
    cap = (1 - ps[-1]) * al / (al - 1) * qs[-1]
    out = {nm: sum((ps[i + 1] - ps[i]) * f(qs[i], qs[i + 1]) for i in range(len(ps) - 1)) + cap
           for nm, f in (("midpoint", A_), ("frustum", He_), ("log-mean", Lm), ("harmonic", H_))}
    out["Pareto"] = sum((ps[i + 1] - ps[i]) * pareto_seg_mean(ps[i], ps[i + 1], qs[i], qs[i + 1])
                        for i in range(len(ps) - 1)) + cap
    return out, al


def main():
    B = parse()
    B.to_csv(RESULTS / "irs_table11_brackets_2008_2023.csv", index=False)
    res, brk, dec, dsc = [], [], [], []
    for yr, g in B.groupby("year"):
        g = g[g.lo >= 1].sort_values("lo")
        N = g.n.sum()
        mu = g.agi.sum() / N
        ps = np.r_[0, np.cumsum(g.n.values)[:-1]] / N
        qs = g.lo.values.astype(float)
        for grid, mask in (("full", np.ones(len(qs), bool)), ("coarse", np.isin(qs, list(COARSE)))):
            e, al = estimate(ps[mask], qs[mask])
            res.append(dict(year=yr, grid=grid, alpha_top=al, true_mean=mu, **{k: 100 * (v / mu - 1) for k, v in e.items()}))
        for i in range(len(qs) - 1):
            a, b = qs[i], qs[i + 1]
            brk.append(dict(year=yr, lo=a, hi=b, actual=g.agi.values[i] / g.n.values[i], midpoint=A_(a, b),
                            frustum=He_(a, b), harmonic=H_(a, b), pareto=pareto_seg_mean(ps[i], ps[i + 1], a, b),
                            share=g.agi.values[i] / g.agi.sum()))
        # body / cap decomposition
        body_true = g.agi.values[:-1].sum() / N
        top_true = g.agi.values[-1] / N
        tot = body_true + top_true
        al = np.log((1 - ps[-2]) / (1 - ps[-1])) / np.log(qs[-1] / qs[-2])
        cap = (1 - ps[-1]) * al / (al - 1) * qs[-1]
        m = (g.agi.values[-1] / g.n.values[-1]) / qs[-1]
        dd = dict(year=yr, top_share=100 * top_true / tot, cap_err_of_total=100 * (cap - top_true) / tot,
                  alpha_hat=al, alpha_from_top_mean=m / (m - 1))
        for nm, f in (("midpoint", A_), ("frustum", He_), ("log-mean", Lm), ("harmonic", H_)):
            dd[nm + "_body"] = 100 * (sum((ps[i + 1] - ps[i]) * f(qs[i], qs[i + 1]) for i in range(len(ps) - 1)) - body_true) / tot
        dd["Pareto_body"] = 100 * (sum((ps[i + 1] - ps[i]) * pareto_seg_mean(ps[i], ps[i + 1], qs[i], qs[i + 1])
                                        for i in range(len(ps) - 1)) - body_true) / tot
        dec.append(dd)
        # descriptors: Pareto-interpolated quantile function, linear in the lowest bracket,
        # Pareto above $10M with the index implied by the top group's mean
        a_top = m / (m - 1)

        def Qf(p, ps=ps, qs=qs, a_top=a_top):
            p = np.asarray(p, float)
            out = np.empty_like(p)
            i = np.clip(np.searchsorted(ps, p, side="right") - 1, 0, len(ps) - 1)
            top = i == len(ps) - 1
            out[top] = qs[-1] * ((1 - p[top]) / (1 - ps[-1])) ** (-1 / a_top)
            b = ~top
            ii = i[b]
            p0, p1, q0, q1 = ps[ii], ps[ii + 1], qs[ii], qs[ii + 1]
            al_ = np.log((1 - p0) / (1 - p1)) / np.log(q1 / q0)
            par = q0 * ((1 - p[b]) / (1 - p0)) ** (-1 / al_)
            lin = q0 + (q1 - q0) * (p[b] - p0) / (p1 - p0)
            out[b] = np.where(ii == 0, lin, par)
            return out

        dsc.append(dict(year=yr, alpha_top=a_top, true_mean=mu, **descriptors(Qf, tail=a_top)))
    R = pd.DataFrame(res)
    R.to_csv(RESULTS / "irs_estimator_errors.csv", index=False, float_format="%.4f")
    pd.DataFrame(brk).to_csv(RESULTS / "irs_bracket_means.csv", index=False, float_format="%.4f")
    D = pd.DataFrame(dec).set_index("year")
    D.to_csv(RESULTS / "irs_body_cap_decomposition.csv", float_format="%.4f")
    pd.DataFrame(dsc).to_csv(RESULTS / "irs_descriptors.csv", index=False, float_format="%.6f")
    rules = ["midpoint", "frustum", "log-mean", "harmonic", "Pareto"]
    for grid in ("full", "coarse"):
        print(grid, "mean |error| %:", R[R.grid == grid][rules].abs().mean().round(2).to_dict())
    print("cap error of total (mean %%): %.2f; alpha_hat %.2f-%.2f; alpha from top mean %.2f-%.2f; top share %.1f-%.1f%%"
          % (D.cap_err_of_total.mean(), D.alpha_hat.min(), D.alpha_hat.max(), D.alpha_from_top_mean.min(),
             D.alpha_from_top_mean.max(), D.top_share.min(), D.top_share.max()))


if __name__ == "__main__":
    main()
