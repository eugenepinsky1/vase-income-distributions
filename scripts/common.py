"""Shared paths, interpolation rules and helpers for the replication scripts.

Every script is deterministic: it reads files under data/ and writes CSV files
under results/. Run them from any directory; paths are resolved from this file.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"
for _p in (DERIVED, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

PHI = (1 + 5 ** 0.5) / 2

# ---------------------------------------------------------------------------
# Two-point interpolation rules (Section 7 of the paper): group mean of a
# bracket whose end incomes are a < b, for a quantile function that is
# linear (A), linear in sqrt (He), exponential (L), or harmonic (H).
# ---------------------------------------------------------------------------
def A_(a, b):
    return (a + b) / 2


def He_(a, b):
    return (a + np.sqrt(a * b) + b) / 3


def L_(a, b):
    if np.isclose(a, b):
        return a
    if a <= 0:
        return 0.0
    return (b - a) / np.log(b / a)


def G_(a, b):
    return np.sqrt(a * b)


def H_(a, b):
    return 0.0 if a * b == 0 else 2 * a * b / (a + b)


RULES = {"midpoint": A_, "frustum": He_, "log-mean": L_, "harmonic": H_}


def pareto_seg_mean(p0, p1, q0, q1):
    """Mean over ranks (p0, p1) of the Pareto law through (p0, q0) and (p1, q1)."""
    al = np.log((1 - p0) / (1 - p1)) / np.log(q1 / q0)
    return q0 * (1 - p0) / (1 - 1 / al) * (1 - ((1 - p1) / (1 - p0)) ** (1 - 1 / al)) / (p1 - p0)


def pareto_cap(ps, qs):
    """Pareto horn cap above the last fractile, index fitted to the last two fractiles.
    Returns (contribution to the mean, fitted alpha)."""
    a = np.log((1 - ps[-2]) / (1 - ps[-1])) / np.log(qs[-1] / qs[-2])
    return a / (a - 1) * qs[-1] * (1 - ps[-1]), a


def body_sum(ps, qs, rule):
    return sum((ps[i + 1] - ps[i]) * rule(qs[i], qs[i + 1]) for i in range(len(ps) - 1))


def load_profiles():
    """Digitized amphora body profiles: dict vase -> (y, x), units of the body width W."""
    P = pd.read_csv(DERIVED / "amphora_profiles.csv")
    return {int(n): (g.y.values, g.x.values) for n, g in P.groupby("vase")}


def load_amphora_tables():
    return pd.read_csv(RAW / "amphora_tables.csv", index_col=0)


def sorted_areas(y, x, n=20000):
    """Cross-sectional areas of n equal-height slices of the body, sorted (the re-stacked vessel)."""
    yy = np.linspace(y.min(), y.max(), n)
    return np.sort(np.pi * np.interp(yy, y, x) ** 2)


def load_life_tables():
    """SSA period life tables (TR2024): year, age x, survivors l, deaths d, e."""
    out = []
    for sex in "FM":
        t = pd.read_excel(RAW / "ssa" / f"PerLifeTables_{sex}_Hist_TR2024.xlsx", header=None, skiprows=5)
        t = t.iloc[:, [0, 1, 3, 4, 7]]
        t.columns = ["year", "x", "l", "d", "e"]
        t = t.dropna().astype({"year": int, "x": int})
        t["sex"] = sex
        out.append(t)
    return pd.concat(out, ignore_index=True)


def life_quantile(l):
    """Quantile function of age at death from survivors l(x) at whole ages, deaths spread
    evenly within each year of age, table closing at the last age + 1. Returns (Q, mean)."""
    ages = np.arange(len(l) + 1)
    S = np.r_[l, 0.0] / l[0]
    F = 1 - S
    return (lambda p: np.interp(p, F, ages)), float(np.sum((S[:-1] + S[1:]) / 2))
