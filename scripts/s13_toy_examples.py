"""Worked examples of the revised paper (Examples 1-3 and 7-12; Figures 2-4, 8-10, 14 and 15).

Three societies of ten people with mean income 5.5: a cylinder (everyone 5.5), a paraboloid
(incomes 1, 2, ..., 10) and a kylix (1, 1, 1, 1, 2, 2, 3, 4, 10, 30); and two grouped tables with
bracket edges 1, 2, 4, 8 whose shares come from Pareto laws with index 2 (table A) and 1 (table B).

Outputs: results/toy_societies.csv  (one row per society: every quantity of Examples 1-3, 7-9)
         results/toy_jumps.csv      (jumps of each society's quantile function and their weights, Example 8)
         results/toy_grouped.csv    (the societies as grouped data: error of the mean by rule, Example 10)
         results/toy_tables.csv     (one row per table and rule: bracket-mean errors, Example 11)
"""
import math
import numpy as np
import pandas as pd
from common import RESULTS

SOCIETIES = {"cylinder": [5.5] * 10, "paraboloid": list(range(1, 11)), "kylix": [1, 1, 1, 1, 2, 2, 3, 4, 10, 30]}


def lmoments(x, m=2_000_000):
    """Population L-moments of the uniform law on the ten incomes (step quantile function)."""
    p = (np.arange(m) + 0.5) / m
    Q = np.sort(x)[(p * len(x)).astype(int)]
    P = [np.ones_like(p), 2 * p - 1, 6 * p * p - 6 * p + 1, 20 * p ** 3 - 30 * p ** 2 + 12 * p - 1]
    return [float(np.mean(Q * w)) for w in P]


def society(name, x):
    x = np.sort(np.array(x, float)); n = len(x); mu = x.mean(); i = np.arange(1, n + 1)
    L = np.cumsum(x) / x.sum()
    cm = np.sum((i - 0.5) / n * x) / x.sum()
    mad = np.abs(x - mu).mean(); M = np.median(x); D = np.abs(x - M).mean()
    lo, hi = x[: n // 2], x[n // 2:]
    Q1, Q3 = np.median(lo), np.median(hi); DL, DR = np.abs(lo - Q1).mean(), np.abs(hi - Q3).mean()
    l1, l2, l3, l4 = lmoments(x)
    gap = i / n - L
    nan = float("nan")
    return dict(society=name, mean=mu, median=M, top1_share=x[-1] / x.sum(), bottom_half_share=L[n // 2 - 1],
                center_of_mass=cm, gini=2 * cm - 1, mean_abs_difference=np.abs(x[:, None] - x[None, :]).mean(),
                shortfall_below_mean=np.clip(mu - x, 0, None).sum(), mad_mean=mad, pietra=mad / (2 * mu),
                pietra_from_lorenz=gap.max(), D=D, mu_L=lo.mean(), mu_R=hi.mean(),
                S=(mu - M) / D if D else nan, Q1=Q1, Q3=Q3, D_L=DL, D_R=DR, K=(DL + DR) / (2 * D) if D else nan,
                lambda1=l1, lambda2=l2, lambda3=l3, lambda4=l4,
                tau3=l3 / l2 if l2 > 1e-12 else nan, tau4=l4 / l2 if l2 > 1e-12 else nan)


RULES = {"midpoint": lambda a, b: (a + b) / 2, "frustum": lambda a, b: (a + math.sqrt(a * b) + b) / 3,
         "logarithmic": lambda a, b: (b - a) / math.log(b / a), "geometric": lambda a, b: math.sqrt(a * b),
         "harmonic": lambda a, b: 2 * a * b / (a + b)}


def stolarsky(a, b, al):
    if al == 1:
        return a * b * math.log(b / a) / (b - a)
    return al / (al - 1) * (a ** (1 - al) - b ** (1 - al)) / (a ** -al - b ** -al)


def tables():
    rows = []
    edges = [1, 2, 4, 8]
    for name, al in (("A", 2), ("B", 1)):
        ps = [1 - e ** (-al) for e in edges]
        for k in range(3):
            a, b = edges[k], edges[k + 1]
            loc = math.log((1 - ps[k]) / (1 - ps[k + 1])) / math.log(b / a)
            true = stolarsky(a, b, al)
            for r, f in RULES.items():
                rows.append(dict(table=name, lo=a, hi=b, share=ps[k + 1] - ps[k], local_index=loc, true_mean=true,
                                 rule=r, estimate=f(a, b), error_pct=100 * (f(a, b) / true - 1)))
    return pd.DataFrame(rows)


def jumps():
    rows = []
    for name, x in SOCIETIES.items():
        x = np.sort(np.array(x, float))
        for k in range(1, len(x)):
            d = x[k] - x[k - 1]
            if d > 0:
                p = k / len(x)
                rows.append(dict(society=name, rank=p, jump=d, w_D=min(p, 1 - p), w_lambda2=p * (1 - p),
                                 w_lambda3=p * (1 - p) * (2 * p - 1)))
    J = pd.DataFrame(rows)
    for c in ("D", "lambda2", "lambda3"):
        J["c_" + c] = J.jump * J["w_" + c]
    return J


def grouped():
    """Persons 1, 3, 5, 7, 9 and 10 published; persons 2, 4, 6, 8 estimated from their published neighbors."""
    rows = []
    for name, x in SOCIETIES.items():
        x = np.sort(np.array(x, float)); pub = x[[0, 2, 4, 6, 8, 9]]
        for r, f in RULES.items():
            est = [f(x[2 * j], x[2 * j + 2]) if x[2 * j + 2] != x[2 * j] else x[2 * j] for j in range(4)]
            mean = (pub.sum() + sum(est)) / 10
            rows.append(dict(society=name, rule=r, est2=est[0], est4=est[1], est6=est[2], est8=est[3],
                             mean=mean, error_pct=100 * (mean / x.mean() - 1)))
        q7, q9 = x[6], x[8]
        a = math.log(0.35 / 0.15) / math.log(q9 / q7) if q9 > q7 else float("inf")
        print(f"{name}: Pareto index from persons 7 and 9 = {a:.3f}")
    return pd.DataFrame(rows)


def main():
    S = pd.DataFrame([society(k, v) for k, v in SOCIETIES.items()])
    S.to_csv(RESULTS / "toy_societies.csv", index=False, float_format="%.4f")
    print(S.set_index("society")[["gini", "center_of_mass", "pietra", "D", "S", "K", "lambda2", "tau3"]].round(3).to_string())
    J = jumps(); J.to_csv(RESULTS / "toy_jumps.csv", index=False, float_format="%.4f")
    print(J.groupby("society")[["c_D", "c_lambda2", "c_lambda3"]].sum().round(3).to_string())
    Gr = grouped(); Gr.to_csv(RESULTS / "toy_grouped.csv", index=False, float_format="%.4f")
    print(Gr.pivot(index="rule", columns="society", values="error_pct").round(2).to_string())
    T = tables()
    T.to_csv(RESULTS / "toy_tables.csv", index=False, float_format="%.4f")
    print(T[T.lo == 1].pivot(index="rule", columns="table", values="error_pct").round(2).to_string())
    # Example 10: the cap of table A
    body = sum(s * RULES["harmonic"](a, b) for (a, b, s) in ((1, 2, 0.75), (2, 4, 0.1875), (4, 8, 0.046875)))
    for al in (2.0, 1.8, 1.1):
        print(f"table A, harmonic body + cap with alpha {al}: mean {body + al / (al - 1) * 8 / 64:.4f}")


if __name__ == "__main__":
    main()
