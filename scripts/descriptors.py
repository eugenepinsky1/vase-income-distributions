"""MAD and L-moment descriptors of a quantile function (Section 5 of the paper).

G = (mean - median) / H,  K = (H_L + H_R) / (2 H)   (MAD skewness and kurtosis, Pinsky & Kundu)
Gini = lambda2 / lambda1,  tau3 = lambda3 / lambda2,  tau4 = lambda4 / lambda2  (L-moments)

The integrals are trapezoid sums over a grid that is fine near p = 1; for a Pareto upper
tail with index `tail`, the integral beyond the grid is added in closed form.
"""
import numpy as np

_pb = np.linspace(0, 0.999, 1_500_001)[:-1]
_pt = 1 - np.logspace(-3, -13, 400_001)
P = np.unique(np.r_[_pb, _pt])


def descriptors(Qf, tail=None):
    Q = Qf(P)
    w = np.diff(P)
    mid = lambda f: 0.5 * (f[1:] + f[:-1])
    I = lambda f: float(np.sum(w * mid(f)))
    eps = 1 - P[-1]

    def tailI(poly1):
        if tail is None:
            return 0.0
        a = tail
        c = Q[-1] * eps ** (1 / a)
        return poly1 * c * eps ** (1 - 1 / a) / (1 - 1 / a)

    P1, P2, P3 = 2 * P - 1, 6 * P ** 2 - 6 * P + 1, 20 * P ** 3 - 30 * P ** 2 + 12 * P - 1
    l1 = I(Q) + tailI(1)
    l2 = I(Q * P1) + tailI(1)
    l3 = I(Q * P2) + tailI(1)
    l4 = I(Q * P3) + tailI(1)
    M = float(Qf(np.array([0.5]))[0])
    q1 = float(Qf(np.array([0.25]))[0])
    q3 = float(Qf(np.array([0.75]))[0])
    H = I(np.abs(Q - M)) + tailI(1)
    HL = 2 * float(np.sum((w * mid(np.abs(Q - q1)))[P[1:] <= 0.5]))
    HR = 2 * (float(np.sum((w * mid(np.abs(Q - q3)))[P[:-1] >= 0.5])) + tailI(1))
    return dict(mean=l1, G=(l1 - M) / H, K=(HL + HR) / (2 * H), gini=l2 / l1, tau3=l3 / l2, tau4=l4 / l2)


def descriptors_sorted(Q):
    """Descriptors of a sample of quantile values Q on the midpoint grid (Table 2)."""
    N = len(Q)
    u = (np.arange(N) + 0.5) / N
    M = np.median(Q)
    H = np.mean(abs(Q - M))
    mu = Q.mean()
    h = N // 2
    lo, hi = Q[:h], Q[h:]
    HL = np.mean(abs(lo - np.median(lo)))
    HR = np.mean(abs(hi - np.median(hi)))
    l2 = np.mean(Q * (2 * u - 1))
    l3 = np.mean(Q * (6 * u ** 2 - 6 * u + 1))
    l4 = np.mean(Q * (20 * u ** 3 - 30 * u ** 2 + 12 * u - 1))
    with np.errstate(divide="ignore", invalid="ignore"):   # gini is undefined when the mean is 0 (normal law)
        return dict(G=(mu - M) / H, K=(HL + HR) / (2 * H), gini=l2 / mu, tau3=l3 / l2, tau4=l4 / l2)
