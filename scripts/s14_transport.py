"""Appendix C: the vessel as a probability distribution (transport and divergences).

Each slice's area divided by the mean area is a density q(u) on the heights u in [0, 1];
for the re-stacked vessel its distribution function is the Lorenz curve, and the cylinder
of equal capacity is the uniform density.

Outputs: results/transport_toys.csv       (W1 = G/2, total variation = Pietra, Theil (KL), MLD (reverse KL),
                                          CV^2 (chi^2), Hellinger^2, Atkinson 1/2 for the three toy societies)
         results/transport_amphorae.csv   (for each amphora: G, W1 in its own order, order ratio Theta,
                                          centroid offset, total variation, Hellinger^2, Atkinson 1/2)
         figures/fig_toy09_transport.png  (Figure A8)
         figures/fig_transport_amphorae.png (Figure A9)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from common import RESULTS, ROOT, load_profiles

FIG = ROOT / "figures"
SOC = {"cylinder": [5.5] * 10, "paraboloid": list(range(1, 11)), "kylix": [1, 1, 1, 1, 2, 2, 3, 4, 10, 30]}
COL = {"cylinder": "#4F86C6", "paraboloid": "#2A9D5C", "kylix": "#D9822B"}
AMC = "#8C510A"


def w1_uniform(a):
    """W1 between the share density of slice incomes a (in the given order, fine grid) and the uniform density."""
    F = np.cumsum(a) / a.sum()
    u = np.arange(1, len(a) + 1) / len(a)
    return np.mean(np.abs(F - u))


def toys():
    rows = []
    for k, x in SOC.items():
        x = np.sort(np.array(x, float)); n = len(x); q = x / x.mean()
        G = np.abs(x[:, None] - x[None, :]).sum() / (2 * n * n * x.mean())
        BC = np.mean(np.sqrt(q))
        rows.append(dict(society=k, G=G, W1=G / 2, TV_Pietra=0.5 * np.mean(abs(q - 1)),
                         Theil_KL=np.mean(q * np.log(q)), MLD_revKL=-np.mean(np.log(q)),
                         CV2_chi2=np.mean((q - 1) ** 2), Hellinger2=1 - BC, Atkinson_half=1 - BC ** 2))
    return pd.DataFrame(rows)


def amphorae(n=4000):
    rows, keep = [], {}
    for v, (y, x) in load_profiles().items():
        yy = np.linspace(y.min(), y.max(), n)
        A = np.pi * np.interp(yy, y, x) ** 2          # own order, foot to mouth
        S = np.sort(A)                                 # re-stacked
        q = A / A.mean(); G2 = w1_uniform(S); W = w1_uniform(A); BC = np.mean(np.sqrt(q))
        cm = np.mean((np.arange(n) + 0.5) / n * q)
        rows.append(dict(vase=v, G=2 * G2, W1_own=W, Theta=W / G2, centroid_gap=cm - 0.5,
                         TV=0.5 * np.mean(abs(q - 1)), H2=1 - BC, A_half=1 - BC ** 2))
        keep[v] = A
    return pd.DataFrame(rows), keep


def fig_toys():
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 3.9), sharex=True, gridspec_kw=dict(hspace=0.38, wspace=0.32))
    for j, (k, x) in enumerate(SOC.items()):
        x = np.sort(np.array(x, float)); q = x / x.mean(); n = 10; e = np.arange(n + 1) / n; c = COL[k]
        G = np.abs(x[:, None] - x[None, :]).sum() / (2 * n * n * x.mean()); TV = 0.5 * np.mean(abs(q - 1)); BC = np.mean(np.sqrt(q))
        ax = axs[0, j]
        for i in range(n):
            if q[i] > 1: ax.fill_between([e[i], e[i + 1]], 1, q[i], color=c, alpha=0.75, lw=0)
            elif q[i] < 1: ax.fill_between([e[i], e[i + 1]], q[i], 1, facecolor="none", edgecolor=c, hatch="////", lw=0)
        ax.stairs(q, e, color=c, lw=1.3); ax.axhline(1, color="0.35", ls="--", lw=0.8)
        if k != "cylinder":
            top = np.argmax(q)
            ax.annotate("", xy=(0.2, 0.55), xytext=(e[top] + 0.03, min(q[top], 3.2) * 0.55 + 0.45),
                        arrowprops=dict(arrowstyle="->", color="0.25", lw=0.9, connectionstyle="arc3,rad=0.25"))
        ax.set_ylim(0, {"cylinder": 2, "paraboloid": 2, "kylix": 5.8}[k]); ax.set_title(k, color=c, loc="left")
        ax.text(0.03, 0.97, f"TV = Pietra = {TV:.2f}\n$W_1$ = G/2 = {G / 2:.2f}", transform=ax.transAxes, va="top", fontsize=7)
        ax2 = axs[1, j]; r = np.sqrt(q)
        ax2.fill_between(np.repeat(e, 2)[1:-1], 1, np.repeat(r, 2), color=c, alpha=0.35, lw=0)
        ax2.stairs(r, e, color=c, lw=1.3); ax2.axhline(1, color="0.35", ls="--", lw=0.8); ax2.set_ylim(0, 2.6)
        ax2.text(0.03, 0.97, f"$H^2$ = {1 - BC:.3f}\n$\\bar r/r_c$ = {BC:.3f}", transform=ax2.transAxes, va="top", fontsize=7)
        ax2.set_xlabel("height (rank) u")
    axs[0, 0].set_ylabel("share density q(u)"); axs[1, 0].set_ylabel("radius / $r_c$")
    for ax, l in zip(axs.flat, "abcdef"):
        ax.text(-0.2, 1.07, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(FIG / "fig_toy09_transport.png", dpi=400, bbox_inches="tight"); plt.close(fig)


def fig_amphorae(D, A, n=4000):
    q = A / A.mean(); u = (np.arange(n) + 0.5) / n; S = np.sort(q)
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.6), gridspec_kw=dict(wspace=0.35, hspace=0.55)); axs = axs.flat
    ax = axs[0]; ax.fill_between(u, 1, np.sqrt(q), color=AMC, alpha=0.3, lw=0)
    ax.plot(u, np.sqrt(q), color=AMC, lw=1.4, label="own order (foot to mouth)")
    ax.plot(u, np.sqrt(S), color=AMC, lw=1.1, ls=":", label="re-stacked"); ax.axhline(1, color="0.35", ls="--", lw=0.8)
    ax.set_xlabel("height u"); ax.set_ylabel("radius / $r_c$"); ax.set_ylim(0, 1.75); ax.legend(loc="lower right", fontsize=7)
    ax.set_title(f"amphora #7 on its side: $H^2$ = {1 - np.mean(np.sqrt(q)):.3f}", loc="left")
    ax = axs[1]; F = np.cumsum(q) / q.sum(); L = np.cumsum(S) / S.sum(); uu = np.arange(1, n + 1) / n
    ax.fill_between(uu, 0, L - uu, color="0.82", lw=0); ax.plot(uu, L - uu, color="0.3", lw=1.1, ls=":", label=f"re-stacked: G/2 = {np.mean(uu - L):.3f}")
    ax.fill_between(uu, 0, F - uu, color=AMC, alpha=0.45, lw=0); ax.plot(uu, F - uu, color=AMC, lw=1.4, label=f"own order: $W_1$ = {np.mean(abs(F - uu)):.3f}")
    ax.axhline(0, color="0.35", lw=0.6); ax.set_xlabel("height u"); ax.set_ylabel("cumulative share $-$ u"); ax.set_ylim(-0.3, 0.03)
    ax.legend(loc="lower right", fontsize=7); ax.set_title("transport in the vase's own order", loc="left")
    ax = axs[2]; ax.scatter(D.G, D.Theta, s=16, color="0.55", lw=0); r7 = D[D.vase == 7].iloc[0]
    ax.scatter([r7.G], [r7.Theta], s=30, color=AMC, zorder=3)
    ax.annotate("#7", (r7.G, r7.Theta), xytext=(5, -3), textcoords="offset points", fontsize=7, color=AMC)
    ax.set_xlabel("Gini G"); ax.set_ylabel("$\\Theta$ = $W_1$(own) / (G/2)"); ax.set_ylim(0.5, 0.9); ax.margins(x=0.1)
    ax.set_title("25 amphorae (n = 25)", loc="left")
    ax = axs[3]; G0 = 0.4; a = (1 / G0 + 1) / 2; s = np.sqrt(2) * norm.ppf((1 + G0) / 2); p = np.linspace(0, 1, 4001)
    Lp = 1 - (1 - p) ** (1 - 1 / a); Ll = norm.cdf(norm.ppf(np.clip(p, 1e-12, 1 - 1e-12)) - s)
    ax.fill_between(p, p - Lp, p - Ll, color="0.75", lw=0, label=f"between: $W_1$ = {np.mean(abs(Lp - Ll)):.3f}")
    ax.plot(p, p - Lp, color="#7b3294", lw=1.4, label="Pareto, $\\alpha$ = 1.75")
    ax.plot(p, p - Ll, color="#008080", lw=1.4, label="lognormal, $\\sigma$ = 0.74")
    ax.set_xlabel("rank p"); ax.set_ylabel("p $-$ L(p)"); ax.set_ylim(0, 0.5); ax.set_title("two laws with the same G = 0.40", loc="left")
    ax.legend(loc="upper left", fontsize=7)
    for ax, l in zip(axs, "abcd"):
        ax.text(-0.16, 1.04, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.savefig(FIG / "fig_transport_amphorae.png", dpi=400, bbox_inches="tight"); plt.close(fig)


def main():
    T = toys(); T.to_csv(RESULTS / "transport_toys.csv", index=False, float_format="%.4f"); print(T.round(3).to_string())
    D, A = amphorae(); D.to_csv(RESULTS / "transport_amphorae.csv", index=False, float_format="%.4f")
    print(D[["G", "Theta", "H2", "A_half"]].describe().round(3).to_string())
    print("amphora #7:", D[D.vase == 7].round(3).to_dict("records")[0])
    fig_toys(); fig_amphorae(D, A[7])


if __name__ == "__main__":
    main()
