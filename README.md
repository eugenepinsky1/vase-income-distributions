# The Vase as an Income Distribution — replication package

Code and data for

> Pinsky, E. *The Vase as an Income Distribution: Lorenz Curves, Pareto Laws and the
> Logarithmic Spiral of Greek Amphorae.* Submitted to *Econometrics* (MDPI), 2026.

The paper reads a population as a vessel: each horizontal slice is a person and its
cross-sectional area that person's income. It tests quick estimators of mean income
built from vase-volume rules on income laws, on 25 Greek amphorae, and on three U.S.
datasets (tax returns, life tables, occupational wages).

Companion repository with the vase measurements of the earlier paper (Shah, Liang &
Pinsky, *Metrology* 2025, 5, 76, https://doi.org/10.3390/metrology5040076):
https://github.com/SidShah2953/Curves-in-Archeology

## Quick start

```bash
python -m pip install -r requirements.txt
python run_all.py            # about 3-5 minutes; writes results/*.csv
```

Each script in `scripts/` can also be run on its own (`python scripts/s05_irs.py`), after
`s01_digitize_profiles.py` has created `data/derived/amphora_profiles.csv`. All scripts are
deterministic: no random numbers, no network access.

## What reproduces what

| Script | Paper | Output in `results/` |
|---|---|---|
| `s01_digitize_profiles.py` | Section 10 (data) | `data/derived/amphora_profiles.csv` — body profiles of the 25 amphorae, units of the body width W |
| `s02_amphora_statistics.py` | Table 1, Table A5, Sections 3, 10 | `amphora7_table1.csv`, `vase_income_stats.csv` (Gini, Pietra, quartiles, top-20% share of each amphora) |
| `s03_spiral_fits.py` | Section 10, Figures 22 and 25, Table A4 | `spiral_fit_full_profile.csv`, `curve_comparison.csv` (spiral vs ellipse vs cubic; body volumes) |
| `s04_estimators.py` | Section 8, Figures 15 and 17 | `estimator_eval_laws.csv`, `estimator_eval_amphorae.csv`, `estimator_averages_*.csv` |
| `s05_irs.py` | Section 8.7 (tax returns), Figure 18, Table 5 | `irs_*.csv` (brackets, errors by year and grid, bracket means, body/cap decomposition, descriptors) |
| `s06_lifetables.py` | Section 8.8 (life tables), Figures 19-20, Table 5 | `lifetable_estimator_errors.csv`, `lifetable_descriptors.csv`, `amphora_lifetable_match.csv` |
| `s07_oews.py` | Section 8.9 (wages), Figure 21, Table 5 | `oews2025_estimator_errors.csv`, `oews_descriptors.csv` |
| `s08_reference_descriptors.py` | Table 2, Figure 8, Sections 5-6 | `reference_descriptors.csv`; checks of the closed forms |

`scripts/common.py` holds the interpolation rules (midpoint, Heronian/frustum,
logarithmic, geometric, harmonic, Pareto) and the data loaders; `scripts/descriptors.py`
holds the MAD skewness and kurtosis (G, K) and the L-moment ratios (Gini, τ3, τ4).

The figures of the paper are in `figures/` as published, except those that contain
museum photographs of vases (Figures 1, 2, 3, 6, 7, 12, 18, 19, 20, 21, 23 and A3), which are
left out for copyright reasons; the numerical panels of Figures 18-21 are reproduced by
`s05`–`s07`. The files in `figures/` and their numbers in the paper:

| File | Figure |
|---|---|
| `fig_pareto_scaling.png` | 1, top row (a, b) |
| `fig_vase_statistics.png` | 4 |
| `fig_example7.png` | 5 |
| `fig_mad_lmoments.png` | 8 |
| `fig_zipf.png` | 9 |
| `fig_exponential_vessel.png` | 10 |
| `fig_hazard_ladder.png` | 11 |
| `fig_selfsimilar_pareto.png` | 14 |
| `fig_estimators.png` | 15 |
| `fig_estimators7.png` | 17 |
| `fig1_spiral_pareto.png` | 22 |
| `fig4_centroids_volumes.png` | 23, left |
| `fig5_discrete_scale.png` | 24 |
| `fig7_profile_fits.png` | 25 |
| `fig6_size_shape.png` | 26 |
| `fig2_classification.png` | A1 |
| `fig3_sector_measures.png` | A2 |
| `figA1_gallery.png` | A4 |

## Data

| Folder | Source | Licence |
|---|---|---|
| `data/raw/irs/` | IRS Statistics of Income, Individual Income Tax Returns, Table 1.1, tax years 2008–2023 (`<yy>in11si.xls`), https://www.irs.gov/statistics/soi-tax-stats-individual-statistical-tables-by-size-of-adjusted-gross-income | U.S. government work, public domain |
| `data/raw/ssa/` | Social Security Administration, period life tables 1900–2021, 2024 Trustees Report (`PerLifeTables_{F,M}_Hist_TR2024.xlsx`), https://www.ssa.gov/oact/HistEst/PerLifeTables/2024/PerLifeTables2024.html | U.S. government work, public domain |
| `data/raw/bls/` | Bureau of Labor Statistics, Occupational Employment and Wage Statistics, May 2025 national estimates (`oesm25nat.zip`), https://www.bls.gov/oes/tables.htm | U.S. government work, public domain |
| `data/raw/tracings/` | Bold body contours traced in Shah, Liang & Pinsky (2025) on the drawings of Caskey, *Geometry of Greek Vases* (Museum of Fine Arts, Boston, 1922) | CC BY 4.0 (from the *Metrology* article) |
| `data/raw/amphora_tables.csv` | Tables A1, A3–A5 of Shah, Liang & Pinsky (2025): height, proportion H/W, three measured points, spiral parameters, volumes | CC BY 4.0 |

Photographs of the vases are not included; they belong to the Museum of Fine Arts, Boston,
and the Yale University Art Gallery. Their records are listed in Table A2 of the paper.

## Requirements

Python 3.9 or later with numpy, pandas, scipy, matplotlib, pillow, openpyxl and xlrd
(see `requirements.txt`).

## Use of generative AI

The generative AI tool Claude (Anthropic) assisted with writing the analysis code. The
scripts are deterministic and every reported number can be reproduced without the AI tool.

## Licence

Code: MIT (see `LICENSE`). Derived data and results: CC BY 4.0. Raw government data are
in the public domain.

## Citation

See `CITATION.cff`, or cite the paper above.
