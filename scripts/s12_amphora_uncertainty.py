"""Amphora profiles: tracing-error propagation and penalized curve comparison (Section 8.1, Appendix E.1).

1. Each digitized profile is perturbed 40 times by a smooth Gaussian error in the half-width
   (sd 0.005 W, correlation length 0.1 W in height); Gini, L-skewness, top-20% share and the
   spiral growth rate k are recomputed.  -> results/revision_amphora_measurement_error.csv
2. Spiral, ellipse arc, cubic, quartic and quintic fits compared by BIC with an effective sample
   size n(1-r1)/(1+r1) from the lag-one autocorrelation of the spiral residuals.
   -> results/revision_curve_bic.csv
"""
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import RESULTS, load_profiles


def sorted_areas(y, x, n=20000):
    yy = np.linspace(y.min(), y.max(), n)
    return np.sort(np.pi * np.interp(yy, y, x) ** 2)


def gini_tau(y, x):
    A = sorted_areas(y, x); p = (np.arange(len(A)) + 0.5) / len(A)
    l1 = A.mean(); l2 = np.mean(A * (2 * p - 1)); l3 = np.mean(A * (6 * p * p - 6 * p + 1))
    return l2 / l1, l3 / l2, A[p > 0.8].sum() / A.sum()


def fit_from(y, x, p0):
    def res(p):
        a, b, lc, k = p
        th = np.unwrap(np.arctan2(y - b, x - a))
        return np.hypot(x - a, y - b) - np.exp(lc) * np.exp(k * th)
    s = least_squares(res, p0, bounds=([-2, -2, -8, -20], [0.49, 3, 3, 20]))
    return s.x[3], s.fun


def ellipse_res(y, x):
    def res(p):
        a, b, A, B = p
        return a + A * np.sqrt(np.clip(1 - ((y - b) / B) ** 2, 0, None)) - x
    return min((least_squares(res, [a0, 0.6, 0.5, 0.8], bounds=([-1, -1, 0.05, 0.2], [0.5, 2, 3, 5])) for a0 in (-0.2, 0, 0.2)),
               key=lambda s: s.cost).fun


def main():
    CP = load_profiles()
    FT = pd.read_csv(RESULTS / "spiral_fit_full_profile.csv", index_col=0)
    rng = np.random.default_rng(7)
    me, gf = [], []
    for n, (y, x) in CP.items():
        r = FT.loc[n]; p0 = [r.alpha, r.beta, np.log(r.c), r.k]
        g0, t0, s0 = gini_tau(y, x)
        ks, gs, ts, ss = [], [], [], []
        for _ in range(40):
            kn = np.exp(-0.5 * ((y[:, None] - np.linspace(y.min(), y.max(), 12)[None, :]) / 0.1) ** 2)
            e = kn @ rng.standard_normal(12); e = 0.005 * e / np.std(e)
            g, t, s = gini_tau(y, x + e); gs.append(g); ts.append(t); ss.append(s)
            ks.append(fit_from(y, x + e, p0)[0])
        me.append(dict(vase=n, gini=g0, gini_sd=np.std(gs), tau3=t0, tau3_sd=np.std(ts), top20=s0, top20_sd=np.std(ss),
                       k=r.k, k_sd=np.std(ks), k_lo=np.quantile(ks, 0.05), k_hi=np.quantile(ks, 0.95)))
        th = np.unwrap(np.arctan2(y - r.beta, x - r.alpha))
        es = np.hypot(x - r.alpha, y - r.beta) - r.c * np.exp(r.k * th)
        R = {"spiral": (es, 4), "ellipse": (ellipse_res(y, x), 4), "cubic": (np.polyval(np.polyfit(y, x, 3), y) - x, 4),
             "quartic": (np.polyval(np.polyfit(y, x, 4), y) - x, 5), "quintic": (np.polyval(np.polyfit(y, x, 5), y) - x, 6)}
        r1 = np.corrcoef(es[:-1], es[1:])[0, 1]; m = len(y); neff = m * (1 - r1) / (1 + r1)
        d = dict(vase=n, n=m, rho1=r1, neff=neff)
        for k_, (res, kp) in R.items():
            rss = np.sum(res ** 2); d["rms_" + k_] = np.sqrt(rss / m); d["bic_" + k_] = neff * np.log(rss / m) + kp * np.log(neff)
        gf.append(d)
    pd.DataFrame(me).to_csv(RESULTS / "revision_amphora_measurement_error.csv", index=False, float_format="%.5f")
    pd.DataFrame(gf).to_csv(RESULTS / "revision_curve_bic.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
