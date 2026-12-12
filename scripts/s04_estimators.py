"""Quick estimators of mean income on income laws and on the 25 amphorae (Section 8).

Outputs in results/:
  estimator_eval_laws.csv        - % error of the mean from the deciles + 99th percentile,
                                   body rule + Pareto cap, seven income laws (Figure 15a)
  estimator_eval_amphorae.csv    - % error of one-, two- and four-segment rules, 2/3*max and
                                   the prismoidal rule on the 25 amphorae (Figure 15b)
  estimator_averages_laws.csv    - simple averages of the rules (Section 8)
  estimator_averages_amphorae.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import gamma as Gm
from common import (RESULTS, PHI, A_, He_, L_, G_, H_, body_sum, pareto_cap, pareto_seg_mean,
                    load_profiles, sorted_areas)


def laws():
    L = {}
    for lab, a in (("Pareto alpha=sqrt2", 2 ** 0.5), ("Pareto alpha=phi", PHI), ("Pareto alpha=sqrt3", 3 ** 0.5)):
        L[lab] = (lambda p, a=a: (1 - p) ** (-1 / a), a / (a - 1))
    for s in (0.5, 0.7, 1.0):
        L[f"lognormal sigma={s}"] = (lambda p, s=s: 0.0 if p <= 0 else np.exp(s * norm.ppf(p)), np.exp(s * s / 2))
    aD, pD = 3.5, 0.6
    L["Dagum a=3.5 p=0.6"] = (lambda p: 0.0 if p <= 0 else (p ** (-1 / pD) - 1) ** (-1 / aD),
                              Gm(pD + 1 / aD) * Gm(1 - 1 / aD) / Gm(pD))
    return L


def pareto_body(ps, qs):
    t = 0.0
    for i in range(len(ps) - 1):
        p0, p1, q0, q1 = ps[i], ps[i + 1], qs[i], qs[i + 1]
        t += (p1 - p0) * (A_(q0, q1) if q0 <= 0 else pareto_seg_mean(p0, p1, q0, q1))
    return t


def main():
    ps = np.r_[np.arange(0, 1, 0.1), 0.99]
    LW = laws()
    rows = {}
    for lab, (Q, mu) in LW.items():
        qs = np.array([Q(p) for p in ps])
        cap, _ = pareto_cap(ps, qs)
        est = {"midpoint": body_sum(ps, qs, A_), "frustum": body_sum(ps, qs, He_), "log-mean": body_sum(ps, qs, L_),
               "harmonic": body_sum(ps, qs, H_), "Pareto": pareto_body(ps, qs)}
        rows[lab] = {k: 100 * ((v + cap) / mu - 1) for k, v in est.items()}
    E = pd.DataFrame(rows).T
    E.to_csv(RESULTS / "estimator_eval_laws.csv", float_format="%.4f")
    print(E.round(2).to_string())

    out = []
    for n, (y, x) in load_profiles().items():
        Ar = sorted_areas(y, x)
        mu = Ar.mean()
        a0, q25, am, q75, a1 = np.quantile(Ar, [0, .25, .5, .75, 1])
        est = {"1 frustum": He_(a0, a1), "1 midpoint": A_(a0, a1), "harmonic (min,max)": H_(a0, a1),
               "2 frusta": (He_(a0, am) + He_(am, a1)) / 2, "2 midpoints": (A_(a0, am) + A_(am, a1)) / 2,
               "4 frusta": np.mean([He_(u, v) for u, v in ((a0, q25), (q25, am), (am, q75), (q75, a1))]),
               "2/3 x max": 2 / 3 * a1, "(min+4 med+max)/6": (a0 + 4 * am + a1) / 6}
        out.append(dict(vase=n, **{k: 100 * (v / mu - 1) for k, v in est.items()}))
    R = pd.DataFrame(out).set_index("vase")
    R.to_csv(RESULTS / "estimator_eval_amphorae.csv", float_format="%.4f")
    print(pd.DataFrame({"mean": R.mean(), "mean|err|": R.abs().mean(), "min": R.min(), "max": R.max()}).round(2).to_string())

    # simple averages of the rules
    rules = {"A": A_, "He": He_, "L": L_, "G": G_, "H": H_}
    combos = {"A": ["A"], "He": ["He"], "L": ["L"], "G": ["G"], "H": ["H"], "(A+G)/2": ["A", "G"], "(A+H)/2": ["A", "H"],
              "(A+He+L)/3": ["A", "He", "L"], "(A+G+H)/3": ["A", "G", "H"], "all five": ["A", "He", "L", "G", "H"]}
    rows = []
    for lab, (Q, mu) in LW.items():
        qs = np.array([Q(p) for p in ps])
        cap, _ = pareto_cap(ps, qs)
        B = {k: body_sum(ps, qs, r) for k, r in rules.items()}
        rows.append(dict(law=lab, **{c: 100 * ((np.mean([B[k] for k in ks]) + cap) / mu - 1) for c, ks in combos.items()}))
    pd.DataFrame(rows).set_index("law").to_csv(RESULTS / "estimator_averages_laws.csv", float_format="%.4f")
    out = []
    for n, (y, x) in load_profiles().items():
        Ar = sorted_areas(y, x)
        mu = Ar.mean()
        a0, am, a1 = np.quantile(Ar, [0, .5, 1])
        one = {k: r(a0, a1) for k, r in rules.items()}
        two = {k: (r(a0, am) + r(am, a1)) / 2 for k, r in rules.items()}
        dd = {f"1 seg {c}": 100 * (np.mean([one[k] for k in ks]) / mu - 1) for c, ks in combos.items()}
        dd.update({f"2 seg {c}": 100 * (np.mean([two[k] for k in ks]) / mu - 1) for c, ks in combos.items()})
        out.append(dd)
    S = pd.DataFrame(out)
    pd.DataFrame({"mean err": S.mean(), "mean |err|": S.abs().mean(), "min": S.min(), "max": S.max()}).to_csv(
        RESULTS / "estimator_averages_amphorae.csv", float_format="%.4f")


if __name__ == "__main__":
    main()
