"""MAD and L-moment descriptors of reference vessels and amphora #7 (Table 2, Figure 8),
and numerical checks of the closed forms in Sections 5 and 6.

Output: results/reference_descriptors.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from common import RESULTS, PHI, load_profiles
from descriptors import descriptors_sorted


def main():
    N = 2_000_000
    u = (np.arange(N) + 0.5) / N
    y, x = load_profiles()[7]
    yy = np.linspace(y.min(), y.max(), N)
    Q7 = np.sort(np.pi * np.interp(yy, y, x) ** 2)
    shapes = {"paraboloid (uniform)": u, "cone": u ** 2, "two-ellipsoid society": 1 - (1 - u) ** 2, "amphora #7": Q7,
              "normal": norm.ppf(u), "lognormal s=0.5": np.exp(0.5 * norm.ppf(u)), "exponential": -np.log(1 - u),
              "Pareto a=3": (1 - u) ** (-1 / 3), "Pareto a=sqrt3": (1 - u) ** (-1 / 3 ** 0.5),
              "Pareto a=phi": (1 - u) ** (-1 / PHI), "Pareto a=sqrt2": (1 - u) ** (-1 / 2 ** 0.5)}
    D = pd.DataFrame({k: descriptors_sorted(v) for k, v in shapes.items()}).T
    D.loc["normal", "gini"] = np.nan
    D.to_csv(RESULTS / "reference_descriptors.csv", float_format="%.6f")
    print(D.round(3).to_string())
    for a in (3, 3 ** 0.5, PHI, 2 ** 0.5):
        print(f"Pareto a={a:.3f}: tau3 = (a+1)/(3a-1) = {(a + 1) / (3 * a - 1):.3f}, "
              f"tau4 = {(a + 1) * (2 * a + 1) / ((3 * a - 1) * (4 * a - 1)):.3f}")
    # central-band identity for the Pareto law: mean over (Q1, Q3) = a/(a-1) (3 Q1 - Q3) / 2
    for a in (0.7, 1.3, PHI, 3):
        Q = lambda p: (1 - p) ** (-1 / a)
        pb = np.linspace(.25, .75, 200001)
        print(f"central band a={a:.3f}: numeric {np.trapezoid(Q(pb), pb) / 0.5:.6f}, "
              f"formula {a / (a - 1) * (3 * Q(.25) - Q(.75)) / 2:.6f}")
    # golden horn identities
    print("alpha = phi: mean/xm = %.6f (phi^2 = %.6f); Gini = %.6f (1/sqrt5 = %.6f)"
          % (PHI / (PHI - 1), PHI ** 2, 1 / (2 * PHI - 1), 5 ** -0.5))


if __name__ == "__main__":
    main()
