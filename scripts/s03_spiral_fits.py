"""Logarithmic-spiral fits to the 25 amphora body profiles (Section 10, Figures 22 and 25, Table A4).

For each profile: least-squares spiral r = c exp(k*theta) about a free pole (alpha, beta)
with free growth rate k, and with k fixed at H/W; an axis-parallel ellipse arc and a cubic
x(y), both with four parameters; body volumes of the fitted spiral, of the published
three-point spiral of the earlier paper, and of the two-ellipsoid rule.

Outputs: results/spiral_fit_full_profile.csv, results/curve_comparison.csv
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.integrate import quad
from scipy.stats import spearmanr
from common import RESULTS, load_profiles, load_amphora_tables


def fit_spiral(y, x, k_fixed=None):
    def unpack(p):
        if k_fixed is None:
            a, b, lc, k = p
        else:
            a, b, lc = p
            k = k_fixed
        return a, b, np.exp(lc), k

    def ang(a, b):
        return np.unwrap(np.arctan2(y - b, x - a))

    def res(p):
        a, b, c, k = unpack(p)
        return np.hypot(x - a, y - b) - c * np.exp(k * ang(a, b))

    best = None
    for a0 in (-0.3, 0.0, 0.2, 0.4):
        for b0 in (0.0, 0.4, 0.8, 1.2, 1.8):
            for k0 in ((-1.4, -0.7, 0.7) if k_fixed is None else (None,)):
                p0 = [a0, b0, np.log(0.2)] + ([k0] if k_fixed is None else [])
                lo = [-2, -2, -8] + ([-20] if k_fixed is None else [])
                hi = [0.49, 3, 3] + ([20] if k_fixed is None else [])
                try:
                    s = least_squares(res, p0, bounds=(lo, hi))
                except Exception:
                    continue
                if best is None or s.cost < best.cost:
                    best = s
    a, b, c, k = unpack(best.x)
    ph = ang(a, b)
    return dict(alpha=a, beta=b, c=c, k=k, th0=ph[0], th2=ph[-1],
                rms=np.sqrt(np.mean(best.fun ** 2)), maxres=np.abs(best.fun).max())


def V_spiral(alpha, c, k, t0, t2):
    xx = lambda t: alpha + c * np.exp(k * t) * np.cos(t)
    dy = lambda t: c * np.exp(k * t) * (k * np.sin(t) + np.cos(t))
    return quad(lambda t: np.pi * xx(t) ** 2 * dy(t), t0, t2, epsabs=1e-13)[0]


def rms_ellipse(y, x):
    def res(p):
        a, b, A, B = p
        return a + A * np.sqrt(np.clip(1 - ((y - b) / B) ** 2, 0, None)) - x
    s = min((least_squares(res, [a0, 0.6, 0.5, 0.8], bounds=([-1, -1, 0.05, 0.2], [0.5, 2, 3, 5]))
             for a0 in (-0.2, 0, 0.2)), key=lambda s: s.cost)
    return np.sqrt(np.mean(s.fun ** 2))


def rms_cubic(y, x):
    c = np.polyfit(y, x, 3)
    return np.sqrt(np.mean((np.polyval(c, y) - x) ** 2))


def main():
    C = load_profiles()
    d = load_amphora_tables()
    out, cmp = [], []
    for n, (y, x) in C.items():
        f = fit_spiral(y, x)
        fK = fit_spiral(y, x, k_fixed=d.loc[n, "k"])
        r = d.loc[n]
        out.append(dict(vase=n, k_HW=r.k, k=f["k"], alpha=f["alpha"], beta=f["beta"], c=f["c"],
                        th0=f["th0"], th2=f["th2"], rms=f["rms"], maxres=f["maxres"],
                        V=V_spiral(f["alpha"], f["c"], f["k"], f["th0"], f["th2"]),
                        rms_HW=fK["rms"], V_HW=V_spiral(fK["alpha"], fK["c"], fK["k"], fK["th0"], fK["th2"]),
                        V_dig=np.pi * np.trapezoid(x ** 2, y), V_ulb=r.V_ulb, V_ell=r.V_ell,
                        V_published3pt=V_spiral(r.alpha, r.c, r.k, r.th0, r.th2)))
        cmp.append(dict(vase=n, spiral=f["rms"], cubic=rms_cubic(y, x), ellipse=rms_ellipse(y, x)))
    FT = pd.DataFrame(out).set_index("vase")
    for col in ("V", "V_HW", "V_published3pt", "V_ell"):
        FT["err_" + col + "_%"] = 100 * (FT[col] - FT.V_dig) / FT.V_dig
    FT["pitch_deg"] = np.degrees(np.arctan(1 / np.abs(FT.k)))
    FT.to_csv(RESULTS / "spiral_fit_full_profile.csv", float_format="%.6f")
    Cm = pd.DataFrame(cmp).set_index("vase")
    Cm.to_csv(RESULTS / "curve_comparison.csv", float_format="%.6f")
    print("RMS (W): spiral median %.4f max %.4f; ellipse median %.4f; cubic median %.4f"
          % (Cm.spiral.median(), Cm.spiral.max(), Cm.ellipse.median(), Cm.cubic.median()))
    print("spiral beats ellipse on %d, cubic on %d of 25" % ((Cm.spiral < Cm.ellipse).sum(), (Cm.spiral < Cm.cubic).sum()))
    print("volume error vs digitized: spiral max |%%| %.2f mean %.2f; published 3-pt mean |%%| %.1f; two-ellipsoid mean |%%| %.1f"
          % (FT["err_V_%"].abs().max(), FT["err_V_%"].abs().mean(), FT["err_V_published3pt_%"].abs().mean(), FT["err_V_ell_%"].abs().mean()))
    print("k = H/W fit: median RMS %.4f, max volume error %.1f%%" % (FT.rms_HW.median(), FT["err_V_HW_%"].abs().max()))
    r, p = spearmanr(np.abs(FT.k), FT.k_HW)
    print(f"Spearman |k| vs H/W: rho={r:.2f} p={p:.2f}")


if __name__ == "__main__":
    main()
