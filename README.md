# The Vase as an Income Distribution — replication package

Code and data for

> Pinsky, E. *The Vase as an Income Distribution: Geometric Rules for Estimating Mean Income
> from Grouped Data.* Submitted to *Econometrics* (MDPI), 2026 (revised version; the first
> version was titled *... Lorenz Curves, Pareto Laws and the Logarithmic Spiral of Greek Amphorae*).

The paper reads a population as a vessel: each horizontal slice is a person and its
cross-sectional area that person's income. Vase-volume rules become estimators of mean income
from grouped data; each classical bracket rule (midpoint, frustum, logarithmic, geometric,
harmonic) is exact at one local Pareto index (Proposition 9). The rules are compared with
established benchmarks on income laws (exact quantiles and a Monte Carlo study), on three U.S.
datasets (tax returns, life tables, occupational wages), and on 25 Greek amphorae.

Companion repository with the vase measurements of the earlier paper (Shah, Liang &
Pinsky, *Metrology* 2025, 5, 76, https://doi.org/10.3390/metrology5040076):
https://github.com/SidShah2953/Curves-in-Archeology

## Quick start

```bash
python -m pip install -r requirements.txt
python run_all.py            # s01-s09, s12, s13: about 5 minutes; writes results/*.csv
python run_all.py --mc       # adds the Monte Carlo study s10-s11 (about 15 minutes on 2 cores)
```

Each script in `scripts/` can also be run on its own (`python scripts/s05_irs.py`), after
`s01_digitize_profiles.py` has created `data/derived/amphora_profiles.csv`; if your Python does
not put the script's folder on the import path, set `PYTHONPATH=scripts`. No script uses the
network. The scripts s01-s09 are deterministic, as is s13; s10-s12 use random numbers with fixed seeds, so
every run reproduces the same results.

## What reproduces what

Section, table and figure numbers refer to the revised paper.

| Script | Paper | Output in `results/` |
|---|---|---|
| `s01_digitize_profiles.py` | Section 8.1, Appendix E.1 (data) | `data/derived/amphora_profiles.csv` — body profiles of the 25 amphorae, units of the body width W |
| `s02_amphora_statistics.py` | Table 1, Table A6, Sections 3 and 8.2 | `amphora7_table1.csv`, `vase_income_stats.csv` (Gini, Pietra, quartiles, top-20% share of each amphora) |
| `s03_spiral_fits.py` | Section 8.1, Figure 21, Table A5, Figure A15 | `spiral_fit_full_profile.csv`, `curve_comparison.csv` (spiral vs ellipse vs cubic; body volumes) |
| `s04_estimators.py` | Section 7.5, Figure 17 | `estimator_eval_laws.csv`, `estimator_eval_amphorae.csv`, `estimator_averages_*.csv` |
| `s05_irs.py` | Section 7.6, Figure 18, Table 8 | `irs_*.csv` (brackets, errors by year and grid, bracket means, body/cap decomposition, descriptors) |
| `s06_lifetables.py` | Section 7.7, Figure 19, Figure A17 | `lifetable_estimator_errors.csv`, `lifetable_descriptors.csv`, `amphora_lifetable_match.csv` |
| `s07_oews.py` | Section 7.8, Figure 20 | `oews2025_estimator_errors.csv`, `oews_descriptors.csv` |
| `s08_reference_descriptors.py` | Table 2, Figure 11, Sections 5-6 | `reference_descriptors.csv`; checks of the closed forms |
| `s09_revision_analyses.py` | Sections 7.4 (exact quantiles), 7.6, 7.7, 7.8; Tables 6, 7, A7; Figure 16b | `revision_exact_quantiles.csv`, `revision_irs_{benchmarks,top_shares,threshold,alpha,noAGI,local_index}.csv`, `revision_lifetable_middle80.csv`, `revision_oews_tails.csv` |
| `s10_montecarlo.py` | Section 7.4, Table 5 | `revision_montecarlo.csv` (every replicate), `revision_montecarlo_summary.csv` (bias, RMSE, failures) |
| `s11_montecarlo_bracketwise.py` | Section 7.4, Table 5 (bracket-wise row) | `revision_montecarlo_bracketwise*.csv` (same samples as s10) |
| `s12_amphora_uncertainty.py` | Section 8.1, Appendix E.1 | `revision_amphora_measurement_error.csv` (tracing-error propagation), `revision_curve_bic.csv` (penalized curve comparison) |
| `s13_toy_examples.py` | Examples 1-3 and 7-12, Figures 2-4, 8-10, 14 and 15 | `toy_societies.csv` (the three societies of ten: Gini, center of mass, Pietra, MAD descriptors, L-moments), `toy_jumps.csv` (L-moments and MAD from the jumps of the quantile function), `toy_grouped.csv` (the societies as grouped data), `toy_tables.csv` (the two doubling-bracket tables) |
| `s14_transport.py` | Appendix C (Table A2, Figures A8, A9) | `transport_amphorae.csv` (earth mover's distance in each amphora's own order, order ratio, total variation, Hellinger, Atkinson 1/2), `transport_toys.csv` (distances of the toy societies from the cylinder) |

`scripts/common.py` holds the interpolation rules (midpoint, Heronian/frustum,
logarithmic, geometric, harmonic, Pareto) and the data loaders; `scripts/descriptors.py`
holds the MAD skewness and kurtosis and the L-moment ratios (Gini, τ3, τ4); in the revised
paper the MAD skewness is written S (it was G) and the MAD about the median D (it was H).
`scripts/revision_tools.py` holds the Stolarsky bracket mean and local Pareto index, the
bracket-wise and global selection rules, and the benchmarks: monotone cubic (PCHIP)
interpolation, a thresholds-only generalized-Pareto interpolation, the robust Pareto midpoint
estimator of von Hippel et al. (2016), and lognormal, Singh-Maddala, Dagum and GB2 fits by
minimum quantile distance (Spasova 2024). Appendix I of the paper documents the settings.

The figures of the paper are in `figures/` as published, except those that contain
museum photographs of vases (Figures 1, 7, 18, 19, 20, A3, A5 bottom row, A6, A7, A11 right,
A14 and A17), which are left out for copyright reasons; the numerical panels of Figures 18-20
are reproduced by `s05`–`s07`. The files in `figures/` and their numbers in the revised paper:

| File | Figure |
|---|---|
| `fig_toy01_three.png` | 2 |
| `fig_toy02_lorenz.png` | 3 |
| `fig_toy03_pietra.png` | 4 |
| `fig_vase_statistics.png` | 5 |
| `fig_example7.png` | 6 |
| `fig_toy04_halves.png` | 8 |
| `fig_toy05_lmoments.png` | 9 |
| `fig_toy06_maps.png` | 10 |
| `fig_mad_lmoments.png` | 11 |
| `fig_exponential_vessel.png` | 12 |
| `fig_hazard_ladder.png` | 13 |
| `fig_toy07_grouped.png` | 14 |
| `fig_toy08_brackets.png` | 15 |
| `fig_stolarsky.png` | 16 |
| `fig_estimators7.png` | 17 |
| `fig7_profile_fits.png` | 21 |
| `fig2_classification.png` | A1 |
| `fig_zipf.png` | A2 |
| `fig_selfsimilar_pareto.png` | A4 |
| `fig_pareto_scaling.png` | A5, top row (a, b) |
| `fig1_spiral_pareto.png` | A10 |
| `fig4_centroids_volumes.png` | A11, left |
| `fig5_discrete_scale.png` | A12 |
| `fig3_sector_measures.png` | A13 |
| `figA1_gallery.png` | A15 |
| `fig_toy09_transport.png` | A8 |
| `fig_transport_amphorae.png` | A9 |
| `fig6_size_shape.png` | A16 |

## Data

| Folder | Source | Licence |
|---|---|---|
| `data/raw/irs/` | IRS Statistics of Income, Individual Income Tax Returns, Table 1.1, tax years 2008–2023 (`<yy>in11si.xls`), https://www.irs.gov/statistics/soi-tax-stats-individual-statistical-tables-by-size-of-adjusted-gross-income | U.S. government work, public domain |
| `data/raw/ssa/` | Social Security Administration, period life tables 1900–2021, 2024 Trustees Report (`PerLifeTables_{F,M}_Hist_TR2024.xlsx`), https://www.ssa.gov/oact/HistEst/PerLifeTables/2024/PerLifeTables2024.html | U.S. government work, public domain |
| `data/raw/bls/` | Bureau of Labor Statistics, Occupational Employment and Wage Statistics, May 2025 national estimates (`oesm25nat.zip`), https://www.bls.gov/oes/tables.htm | U.S. government work, public domain |
| `data/raw/tracings/` | Bold body contours traced in Shah, Liang & Pinsky (2025) on the drawings of Caskey, *Geometry of Greek Vases* (Museum of Fine Arts, Boston, 1922) | CC BY 4.0 (from the *Metrology* article) |
| `data/raw/amphora_tables.csv` | Tables A1, A3–A5 of Shah, Liang & Pinsky (2025): height, proportion H/W, three measured points, spiral parameters, volumes | CC BY 4.0 |

Photographs of the vases are not included; they belong to the Museum of Fine Arts, Boston,
and the Yale University Art Gallery. Their records are listed in Table A3 of the paper.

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
