"""Digitize the body profiles of Caskey's 25 amphorae from the bold contours traced
in Shah, Liang & Pinsky (2025) on Caskey's drawings (data/raw/tracings/p_<n>.jpg).

Output: data/derived/amphora_profiles.csv with columns vase, y, x (units of the body
width W, base of the body at y = 0, kept up to the shoulder height y2 of Table A3 of
the earlier paper), and data/derived/amphora_profiles_full.csv (whole contour).
"""
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from common import RAW, DERIVED, load_amphora_tables


def first_after_stroke(row):
    """Starting at the axis column, skip the axis stroke and the white gap; return the
    centre of the next dark stroke (the traced contour)."""
    i, n = 0, len(row)
    while i < n and row[i]:
        i += 1
    while i < n and not row[i]:
        i += 1
    if i >= n:
        return np.nan
    j = i
    while j < n and row[j]:
        j += 1
    return (i + j - 1) / 2


def longest_run(mask):
    best, s = (0, 0, 0), None
    for i, v in enumerate(np.r_[mask, False]):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s > best[0]:
                best = (i - s, s, i - 1)
            s = None
    return best[1], best[2]


def profile(n, thr=110, open_px=3):
    g = np.asarray(Image.open(RAW / "tracings" / f"p_{n}.jpg").convert("L"), float)
    th = ndi.binary_opening(g < thr, structure=np.ones((open_px, open_px)))   # bold strokes only
    H, Wd = th.shape
    cols = th[:, Wd // 4:3 * Wd // 4].sum(0)
    ax = Wd // 4 + int(np.argmax(cols))                                      # vertical axis
    band = th[:, max(ax - 2, 0):ax + 3].any(1)
    top, bot = longest_run(band)
    ys = np.arange(top, bot + 1)
    xr = np.array([first_after_stroke(th[y, ax:]) for y in ys])
    xl = np.array([first_after_stroke(th[y, :ax + 1][::-1]) for y in ys])
    w = (xr + xl) / 2                                                       # mean of both halves
    k = len(ys) - 1
    while k > 0 and (np.isnan(w[k]) or abs(w[k] - w[k - 3]) > 15):           # drop base-line rows
        k -= 1
    ys, w = ys[:k + 1], w[:k + 1]
    hw = np.nanmax(w)
    y_rel, x_rel = (bot - ys) / (2 * hw), w / (2 * hw)
    o = np.argsort(y_rel)
    return y_rel[o], x_rel[o]


def clean(y, x):
    m = np.isfinite(x)
    y, x = y[m], x[m]
    ref = np.median(x[(y > 0.04) & (y < 0.08)])
    bad = (y < 0.04) & (x > ref + 0.04)
    return y[~bad], x[~bad]


def main():
    d = load_amphora_tables()
    body, full = [], []
    for n in range(1, 26):
        y, x = clean(*profile(n))
        full.append(pd.DataFrame(dict(vase=n, y=y, x=x)))
        m = (y >= 0) & (y <= d.loc[n, "y2"])
        body.append(pd.DataFrame(dict(vase=n, y=y[m], x=x[m])))
    B = pd.concat(body)
    B.to_csv(DERIVED / "amphora_profiles.csv", index=False, float_format="%.6f")
    pd.concat(full).to_csv(DERIVED / "amphora_profiles_full.csv", index=False, float_format="%.6f")
    V = B.groupby("vase").apply(lambda g: np.pi * np.trapezoid(g.x ** 2, g.y), include_groups=False)
    print("points per profile:", B.groupby("vase").size().min(), "-", B.groupby("vase").size().max())
    print("body volume (W^3), first five:", V.head().round(3).tolist())


if __name__ == "__main__":
    main()
