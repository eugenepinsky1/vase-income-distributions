"""Case study: hourly wages within 771 detailed occupations, BLS OEWS May 2025
(Section 8.9, Figure 21).

The five published percentiles bound the body; the bottom and top tenths are filled by
a lognormal fitted to the two nearest percentiles at each end (or, for comparison, by a
Pareto cap and a linear lower extension).

Outputs in results/:
  oews2025_estimator_errors.csv - % error of the mean hourly wage, by occupation and tail model
  oews_descriptors.csv          - descriptors of the lognormal fitted to each occupation
"""
import zipfile
import io
import numpy as np
import pandas as pd
from scipy.stats import norm
from common import RAW, RESULTS, A_, He_, H_, pareto_seg_mean
from descriptors import descriptors

z = norm.ppf
P5 = np.array([.10, .25, .50, .75, .90])
MINW = 7.25
Lm = lambda a, b: np.where(np.isclose(a, b), a, (b - a) / np.log(b / a))
PCT = ["H_PCT10", "H_PCT25", "H_MEDIAN", "H_PCT75", "H_PCT90"]


def load():
    with zipfile.ZipFile(RAW / "bls" / "oesm25nat.zip") as zf:
        name = [n for n in zf.namelist() if n.endswith(".xlsx") and "nat" in n.lower()][0]
        d = pd.read_excel(io.BytesIO(zf.read(name)), sheet_name=0)
    det = d[d.O_GROUP == "detailed"].copy()
    for c in ["H_MEAN"] + PCT + ["TOT_EMP"]:
        det[c] = pd.to_numeric(det[c], errors="coerce")
    n0 = len(det)
    det = det.dropna(subset=["H_MEAN"] + PCT)
    q = det[PCT].values
    det = det[(np.diff(q, axis=1) > 0).all(axis=1)].copy()
    print(f"detailed occupations {n0}; kept {len(det)} with published, strictly increasing hourly percentiles")
    return det


def tails(q, mode):
    if mode == "lognormal":
        s_hi = np.log(q[4] / q[3]) / (z(.9) - z(.75))
        m_hi = np.log(q[4]) - s_hi * z(.9)
        top = np.exp(m_hi + s_hi ** 2 / 2) * norm.cdf(s_hi - z(.9))
        s_lo = np.log(q[1] / q[0]) / (z(.25) - z(.1))
        m_lo = np.log(q[0]) - s_lo * z(.1)
        bot = np.exp(m_lo + s_lo ** 2 / 2) * norm.cdf(z(.1) - s_lo)
    else:
        al = np.log(0.25 / 0.10) / np.log(q[4] / q[3])
        top = 0.10 * al / (al - 1) * q[4] if al > 1 else np.nan
        q0 = max(MINW, q[0] - (q[1] - q[0]) * (0.10 / 0.15))
        bot = 0.10 * (q0 + q[0]) / 2
    return bot, top


def estimate(q, mode):
    bot, top = tails(q, mode)
    out = {nm: bot + top + float(sum((P5[i + 1] - P5[i]) * fn(q[i], q[i + 1]) for i in range(4)))
           for nm, fn in (("midpoint", A_), ("frustum", He_), ("log-mean", Lm), ("harmonic", H_))}
    out["Pareto"] = bot + top + float(sum((P5[i + 1] - P5[i]) * pareto_seg_mean(P5[i], P5[i + 1], q[i], q[i + 1]) for i in range(4)))
    return out


def main():
    det = load()
    rows = []
    for _, r in det.iterrows():
        q = r[PCT].values.astype(float)
        for mode in ("lognormal", "pareto"):
            e = estimate(q, mode)
            rows.append(dict(occ=r.OCC_CODE, title=r.OCC_TITLE, emp=r.TOT_EMP, mean=r.H_MEAN, spread=q[4] / q[0],
                             mean_over_median=r.H_MEAN / r.H_MEDIAN, tails=mode,
                             **{k: 100 * (v / r.H_MEAN - 1) for k, v in e.items()}))
    O = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna()
    O.to_csv(RESULTS / "oews2025_estimator_errors.csv", index=False, float_format="%.6f")
    rules = ["midpoint", "frustum", "log-mean", "harmonic", "Pareto"]
    for mode in ("lognormal", "pareto"):
        o = O[O.tails == mode].copy()
        print(f"tails {mode}: median |err| %", o[rules].abs().median().round(2).to_dict())
        if mode == "lognormal":
            print("   mean err %", o[rules].mean().round(2).to_dict())
            w = o.emp / o.emp.sum()
            print("   employment-weighted err %", {c: round(float((o[c] * w).sum()), 2) for c in rules})
            o["bin"] = pd.qcut(o.spread, 5)
            t = o.groupby("bin", observed=True)[rules].apply(lambda g: g.abs().median())
            print("   best rule by spread quintile:", t.idxmin(axis=1).tolist())
    lg = O[O.tails == "lognormal"]
    print("p90/p10 median %.2f range %.2f-%.2f; mean > median in %.0f%%"
          % (lg.spread.median(), lg.spread.min(), lg.spread.max(), 100 * (lg.mean_over_median > 1).mean()))

    # descriptors of a lognormal fitted to the five percentiles
    zz = z(P5)
    fits = np.array([np.polyfit(zz, np.log(r), 1) for r in det[PCT].values])
    det["sigma"], det["mu_log"] = fits[:, 0], fits[:, 1]
    det["fit_mean_err"] = 100 * (np.exp(det.mu_log + det.sigma ** 2 / 2) / det.H_MEAN - 1)
    sg = np.round(np.arange(0.05, 1.41, 0.01), 2)
    tab = pd.DataFrame([dict(sigma=s, **descriptors(lambda p, s=s: np.exp(s * z(np.clip(p, 1e-15, 1 - 1e-15))))) for s in sg])
    for c in ["G", "K", "gini", "tau3", "tau4"]:
        det[c] = np.interp(det.sigma, tab.sigma, tab[c])
    lg = lg.copy()
    lg["best"] = lg[rules].abs().idxmin(axis=1)
    det = det.merge(lg[["occ", "best"]], left_on="OCC_CODE", right_on="occ", how="left")
    det[["OCC_CODE", "OCC_TITLE", "TOT_EMP", "H_MEAN", "sigma", "fit_mean_err", "G", "K", "gini", "tau3", "tau4", "best"]].to_csv(
        RESULTS / "oews_descriptors.csv", index=False, float_format="%.6f")
    print(det[["G", "K", "gini", "tau3", "tau4"]].describe().loc[["min", "50%", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
