"""Estimators and benchmark methods used in the revision (Section 7).

Every estimator takes the same information: incomes qs at population ranks ps
(ps[0] may be 0, the lowest income), and returns an estimate of the mean.
The top group above ps[-1] is always handled by the method's own tail rule.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.special import betaincinv, betaln, gammaln
from scipy.stats import norm
from common import A_, He_, H_, G_, pareto_seg_mean

PHI = (1 + 5 ** 0.5) / 2


def L_(a, b):
    if a <= 0:
        return 0.0
    if np.isclose(a, b):
        return a
    return (b - a) / np.log(b / a)


# ---------------------------------------------------------------------------
# Stolarsky means and local Pareto indices
# ---------------------------------------------------------------------------
def bracket_mean_power(a, b, al):
    """Mean income in [a, b] when the density there is proportional to x^(-al-1)
    (a local Pareto law with index al, any real al): the Stolarsky mean S_{1-al,-al}(a, b)."""
    if np.isclose(a, b):
        return a
    if np.isclose(al, 0):
        return (b - a) / np.log(b / a)
    if np.isclose(al, 1):
        return a * b * np.log(b / a) / (b - a)
    return al / (al - 1) * (a ** (1 - al) - b ** (1 - al)) / (a ** (-al) - b ** (-al))


# index at which each classical rule is exact
EXACT_INDEX = {"midpoint": -1.0, "frustum": -0.5, "log-mean": 0.0, "geometric": 0.5, "harmonic": 2.0}


def local_index(p0, p1, q0, q1):
    """Local Pareto index of a bracket from its end ranks and end incomes."""
    if q0 <= 0 or np.isclose(q0, q1):
        return np.nan
    return np.log((1 - p0) / (1 - p1)) / np.log(q1 / q0)


# ---------------------------------------------------------------------------
# Top cap
# ---------------------------------------------------------------------------
def alpha_top(ps, qs, j=None):
    """Pareto index fitted to the fractiles j-1 and j (default the last two)."""
    j = len(ps) - 1 if j is None else j
    return np.log((1 - ps[j - 1]) / (1 - ps[j])) / np.log(qs[j] / qs[j - 1])


def cap_mean(ps, qs, kind="mean"):
    a = alpha_top(ps, qs)
    u, w = qs[-1], 1 - ps[-1]
    if kind == "mean":
        return w * a / (a - 1) * u if a > 1 else np.nan
    if kind == "harmonic":        # robust Pareto midpoint estimator (von Hippel et al. 2016)
        return w * u * (1 + 1 / a)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Body rules
# ---------------------------------------------------------------------------
def body(ps, qs, rule):
    f = {"midpoint": A_, "frustum": He_, "log-mean": L_, "geometric": G_, "harmonic": H_}.get(rule)
    t = 0.0
    for i in range(len(ps) - 1):
        p0, p1, q0, q1 = ps[i], ps[i + 1], qs[i], qs[i + 1]
        if rule == "Pareto":
            t += (p1 - p0) * (A_(q0, q1) if q0 <= 0 or np.isclose(q0, q1) else pareto_seg_mean(p0, p1, q0, q1))
        else:
            t += (p1 - p0) * f(q0, q1)
    return t


def rule_estimate(ps, qs, rule):
    return body(ps, qs, rule) + cap_mean(ps, qs)


def bracketwise_estimate(ps, qs):
    """Each bracket uses the fixed rule whose exactness index is nearest to the bracket's own
    local Pareto index (midpoint where the index is undefined); Pareto cap on top."""
    names = ["midpoint", "frustum", "log-mean", "geometric", "harmonic"]
    f = {"midpoint": A_, "frustum": He_, "log-mean": L_, "geometric": G_, "harmonic": H_}
    t = 0.0
    for i in range(len(ps) - 1):
        a = local_index(ps[i], ps[i + 1], qs[i], qs[i + 1])
        r = "midpoint" if not np.isfinite(a) else min(names, key=lambda n: abs(EXACT_INDEX[n] - a))
        t += (ps[i + 1] - ps[i]) * f[r](qs[i], qs[i + 1])
    return t + cap_mean(ps, qs)


def selected_rule(ps, qs, weights=True):
    """Selection rule: the fixed rule whose exactness index is nearest to the
    (population-weighted) median local Pareto index of the body brackets."""
    al, w = [], []
    for i in range(len(ps) - 1):
        a = local_index(ps[i], ps[i + 1], qs[i], qs[i + 1])
        if np.isfinite(a):
            al.append(a)
            w.append(ps[i + 1] - ps[i])
    al, w = np.array(al), np.array(w)
    o = np.argsort(al)
    cw = np.cumsum(w[o]) / w.sum()
    med = al[o][np.searchsorted(cw, 0.5)]
    names = ["midpoint", "frustum", "log-mean", "harmonic"]
    best = min(names, key=lambda r: abs(EXACT_INDEX[r] - med))
    return best, med


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def _integrate_quantile(Qf, p0, p1, n=4001):
    p = np.linspace(p0, p1, n)
    return np.trapezoid(Qf(p), p)


def pchip_estimate(ps, qs):
    """Monotone cubic (PCHIP) interpolation of the quantile function, Pareto cap on top."""
    f = PchipInterpolator(ps, qs, extrapolate=False)
    return _integrate_quantile(f, ps[0], ps[-1]) + cap_mean(ps, qs)


def pareto_curve_estimate(ps, qs):
    """Thresholds-only version of generalized Pareto interpolation (Blanchet, Fournier and
    Piketty 2022): phi = -log(1-p) is interpolated as a monotone cubic in log q, which makes
    the local Pareto index vary smoothly across brackets; Pareto cap on top."""
    m = qs > 0
    x, y = np.log(qs[m]), -np.log1p(-ps[m])
    phi = PchipInterpolator(x, y, extrapolate=False)
    xx = np.linspace(x[0], x[-1], 20001)
    yy = phi(xx)
    pp = -np.expm1(-yy)
    Qf = lambda p: np.exp(np.interp(p, pp, xx))
    lo = 0.0
    if not m.all():                       # brackets with a zero lower end: midpoint
        k = np.argmax(m)
        lo = sum((ps[i + 1] - ps[i]) * A_(qs[i], qs[i + 1]) for i in range(k))
    return lo + _integrate_quantile(Qf, ps[m][0], ps[-1]) + cap_mean(ps, qs)


def rpme_estimate(ps, qs):
    """Robust Pareto midpoint estimator (von Hippel, Scarpino and Holas 2016): bin midpoints,
    and for the top bin the harmonic mean of a Pareto law fitted to the top two bins."""
    return body(ps, qs, "midpoint") + cap_mean(ps, qs, "harmonic")


# ----- parametric families: quantile functions and means ---------------------
def gb2_quantile(u, a, b, p, q):
    z = betaincinv(p, q, np.clip(u, 1e-12, 1 - 1e-12))
    return b * (z / (1 - z)) ** (1 / a)


def gb2_mean(a, b, p, q):
    if a * q <= 1:
        return np.inf
    return b * np.exp(betaln(p + 1 / a, q - 1 / a) - betaln(p, q))


FAMILIES = {
    "lognormal": dict(k=2, Q=lambda u, m, s: np.exp(m + np.exp(s) * norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))),
                      mean=lambda m, s: np.exp(m + np.exp(s) ** 2 / 2)),
    "Singh-Maddala": dict(k=3, Q=lambda u, la, lb, lq: gb2_quantile(u, np.exp(la), np.exp(lb), 1.0, np.exp(lq)),
                          mean=lambda la, lb, lq: gb2_mean(np.exp(la), np.exp(lb), 1.0, np.exp(lq))),
    "Dagum": dict(k=3, Q=lambda u, la, lb, lp: gb2_quantile(u, np.exp(la), np.exp(lb), np.exp(lp), 1.0),
                  mean=lambda la, lb, lp: gb2_mean(np.exp(la), np.exp(lb), np.exp(lp), 1.0)),
    "GB2": dict(k=4, Q=lambda u, la, lb, lp, lq: gb2_quantile(u, np.exp(la), np.exp(lb), np.exp(lp), np.exp(lq)),
                mean=lambda la, lb, lp, lq: gb2_mean(np.exp(la), np.exp(lb), np.exp(lp), np.exp(lq))),
}


def mqd_fit(ps, qs, family, starts=None):
    """Minimum quantile distance fit (Spasova 2024) to the positive fractiles strictly inside
    (0, 1): least squares on log incomes. Returns (estimated mean, parameters)."""
    m = (qs > 0) & (ps > 0) & (ps < 1)
    u, lq = ps[m], np.log(qs[m])
    F = FAMILIES[family]
    med = np.exp(np.interp(0.5, u, lq))
    if starts is None:
        lb = np.log(med)
        starts = {"lognormal": [[lb, np.log(0.7)], [lb, np.log(0.4)], [lb, np.log(1.0)]],
                  "Singh-Maddala": [[np.log(2.5), lb, np.log(1.5)], [np.log(3.5), lb, np.log(1.0)], [np.log(1.8), lb + 0.3, np.log(3.0)]],
                  "Dagum": [[np.log(3.5), lb, np.log(0.6)], [np.log(2.5), lb, np.log(1.0)], [np.log(4.5), lb, np.log(0.4)]],
                  "GB2": [[np.log(2.5), lb, np.log(1.0), np.log(1.5)], [np.log(3.5), lb, np.log(0.7), np.log(1.0)],
                          [np.log(1.5), lb, np.log(2.0), np.log(3.0)]]}[family]
    best = None
    for s0 in starts:
        try:
            r = least_squares(lambda th: np.log(F["Q"](u, *th)) - lq, s0, method="trf", max_nfev=400)
        except Exception:
            continue
        if np.all(np.isfinite(r.fun)) and (best is None or r.cost < best.cost):
            best = r
    if best is None:
        return np.nan, None
    return float(F["mean"](*best.x)), best.x


ALL_METHODS = ["midpoint", "frustum", "log-mean", "harmonic", "Pareto", "selected", "bracket-wise",
               "PCHIP", "Pareto-curve spline", "RPME", "MQD lognormal", "MQD Singh-Maddala", "MQD Dagum", "MQD GB2"]


def all_estimates(ps, qs, methods=ALL_METHODS):
    out = {}
    for mth in methods:
        try:
            if mth in ("midpoint", "frustum", "log-mean", "harmonic", "Pareto"):
                out[mth] = rule_estimate(ps, qs, mth)
            elif mth == "selected":
                out[mth] = rule_estimate(ps, qs, selected_rule(ps, qs)[0])
            elif mth == "bracket-wise":
                out[mth] = bracketwise_estimate(ps, qs)
            elif mth == "PCHIP":
                out[mth] = pchip_estimate(ps, qs)
            elif mth == "Pareto-curve spline":
                out[mth] = pareto_curve_estimate(ps, qs)
            elif mth == "RPME":
                out[mth] = rpme_estimate(ps, qs)
            elif mth.startswith("MQD "):
                out[mth] = mqd_fit(ps, qs, mth[4:])[0]
        except Exception:
            out[mth] = np.nan
    return out
