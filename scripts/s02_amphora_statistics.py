"""Amphorae read as societies (Sections 3, 10, Table 1 and Table A5 of the paper).

Outputs in results/:
  vase_income_stats.csv     - income statistics of each amphora (slice = person, area = income)
  amphora7_table1.csv       - the numbers of Table 1 (amphora #7)
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common import RESULTS, load_profiles, load_amphora_tables


def income_stats(y, x, ng=20000):
    yy = np.linspace(y.min(), y.max(), ng)
    A = np.pi * np.interp(yy, y, x) ** 2
    a = np.sort(A) / np.sort(A).mean()
    L = np.concatenate([[0], np.cumsum(a)]) / a.sum()
    pp = np.linspace(0, 1, len(L))
    G = 1 - 2 * np.trapezoid(L, pp)
    t = np.linspace(0, 1, ng)
    cm = np.trapezoid(t * a, t) / np.trapezoid(a, t)
    mad = np.mean(np.abs(a - 1))
    q = lambda p: np.quantile(a, p)
    return dict(median=q(.5), q1=q(.25), q3=q(.75), IQR=q(.75) - q(.25), mad=mad, pietra=np.max(pp - L),
                gini=G, gini_cm=2 * cm - 1, top20=1 - np.interp(0.8, pp, L), minmax=a.min() / a.max(),
                alpha_eq=(1 + 1 / G) / 2)


def table1(y, x, Hcm=30.70, k=1.4470, N=200001):
    Wcm = Hcm / k
    yy = np.linspace(y.min(), y.max(), N)
    rr = np.interp(yy, y, x)
    A = np.pi * rr ** 2
    hb = yy[-1] - yy[0]
    As = np.sort(A)
    mu = A.mean()
    q = lambda p: np.quantile(A, p)
    p = np.arange(1, N + 1) / N
    L = np.cumsum(As) / As.sum()
    G = 1 - 2 * np.trapezoid(L, p)
    MAD = np.mean(abs(A - mu))
    cm = np.sum(As * np.linspace(0, 1, N)) / np.sum(As)
    Ahalf = np.trapezoid(rr, yy)
    xbar = np.trapezoid(rr ** 2 / 2, yy) / Ahalf
    iy1 = np.argmax(A)
    cm2 = Wcm ** 2
    rows = {
        "body height (W)": hb, "population (1 mm slices)": hb * Wcm * 10,
        "base radius x0 (W)": rr[0], "poorest income (cm2)": A.min() * cm2,
        "maximal radius (W)": rr[iy1], "height of maximum (W)": yy[iy1], "richest income (cm2)": A.max() * cm2,
        "Q1 (cm2)": q(.25) * cm2, "median (cm2)": q(.5) * cm2, "Q3 (cm2)": q(.75) * cm2,
        "radius at Q1 (W)": np.sqrt(q(.25) / np.pi), "radius at median (W)": np.sqrt(q(.5) / np.pi),
        "radius at Q3 (W)": np.sqrt(q(.75) / np.pi), "equal-capacity cylinder radius (W)": np.sqrt(mu / np.pi),
        "mean income (cm2)": mu * cm2, "volume (W^3)": mu * hb, "total income (litres)": mu * hb * Wcm ** 3 / 1000,
        "centre of mass of re-stacked vessel (relative height)": cm, "Gini": G, "Gini as 2*cm-1": 2 * cm - 1,
        "Pietra": MAD / (2 * mu), "MAD / mean": MAD / mu,
        "half-section area A (W^2)": Ahalf, "centroid xbar (W)": xbar,
        "Pappus mean 2*pi*xbar*A/h (cm2)": 2 * np.pi * xbar * Ahalf / hb * cm2,
        "share earning more than the mean": np.mean(A > mu),
    }
    return pd.Series(rows)


def main():
    C = load_profiles()
    d = load_amphora_tables()
    I = pd.DataFrame({n: income_stats(*C[n]) for n in range(1, 26)}).T
    I.index.name = "vase"
    I.to_csv(RESULTS / "vase_income_stats.csv", float_format="%.6f")
    print("Gini range %.3f-%.3f, median %.3f; median > mean in %d of 25"
          % (I.gini.min(), I.gini.max(), I.gini.median(), (I["median"] > 1).sum()))
    for c in ("gini", "top20", "median"):
        r, pv = spearmanr(I[c], d.k)
        print(f"Spearman {c} vs H/W: rho={r:.2f} p={pv:.3f}")
    T = table1(*C[7])
    T.to_csv(RESULTS / "amphora7_table1.csv", header=["value"], float_format="%.6f")
    print(T.round(3).to_string())


if __name__ == "__main__":
    main()
