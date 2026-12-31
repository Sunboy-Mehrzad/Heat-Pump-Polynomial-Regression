# CADMUS-MA03 heat pump regression

## Input data

Open the [DOE CADMUS-MA03 site page](https://heatpumpdata.energy.gov/data/sites/cadmus-site-ma03). Under **Data Downloads**, choose unit `cadmus_sitema03_unit1`. DOE lists the hourly CSV and the original workbook `MA_03_original.xlsx` there. The manuscript run uses the study's prepared workbook `For_Code_New.xlsx`. The prepared workbook For_Code_New.xlsx is included in this repository for reproducing the manuscript results. The public DOE files are the upstream data. An exact extraction recipe from those files to the prepared workbook was not available for verification.

The expected SHA-256 of the prepared workbook is
`04b1bcfc9a59601e46fd74bcb12049caee9eb32a574b5845cb02117ab78fb974`.
Keep the workbook in the repository root or pass its path. The release package contains the code and aggregate reference outputs.

## Run

This revision was verified with Python 3.12 and the dependency versions in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python analysis/heat_pump_analysis.py --data For_Code_New.xlsx --output regression_results
```

Alternatively, open `Heat_Pump_Polynomial_Regression.ipynb` at the repository root and run all cells. Both paths call the same entry point. Coefficient conversion and the paired moving-block bootstrap are called internally from `analysis/supplementary_analysis.py`.

The run writes 600 dpi PNG and vector PDF figures to `regression_results/figures/`, CSV and LaTeX tables to `regression_results/tables/`, and predictions to `regression_results/data/`. The manifest records versions, input hash, timestamp audit, splits, and selected hyperparameters. Both fall-back records are retained, with the hour audit computed in elapsed time. The unregularized solver discards singular values at a relative threshold of 1e-6 to reproduce the study ranks.

## Manuscript output map

| Manuscript item | Source or generated output |
|---|---|
| Table 1 | Methodological comparison from the cited literature, editable in the manuscript |
| Table 2 | DOE site and Cadmus report, pages 100–102, editable in the manuscript |
| Table 3 | Variable names and definitions from the workbook and source glossary, editable in the manuscript |
| Table 4 | `screening_counts.csv` |
| Table 5 | `part_a_degree_comparison.csv` |
| Table 6 | `part_a_max_underprediction_neighbor_records.csv` |
| Table 7 | `part_a_max_overprediction_neighbor_records.csv` |
| Table 8 | `part_b_degree_comparison.csv`, supported by `part_b_split_dates.csv` and `part_b_cv_fold_audit.csv` |
| Table 9 | `test_comparison.csv`, rows in manuscript order, and `ridge_alpha_selection.csv` |
| Table A1 (Appendix C) | `selected_model_coefficients.csv` |
| Table A2 (Appendix C) | `paired_bootstrap_intervals.csv` |
| Figures 1–9 | Generated files `fig01_*` through `fig09_*`, in manuscript order |

For Tables 4–9 and A1–A2, select and round the corresponding fields using the units and precision of the manuscript tables. The generated LaTeX tables include extra audit fields in some cases. To update plots in Overleaf, copy the nine numbered PNGs into the Overleaf project's `figures/` directory. Reference outputs are included for comparison. The archived degree-four ridge CV(RMSE) is 8.3%, and the regenerated ridge R² rounds to 0.967 at three decimals.

The held-out block contains 712 retained records. The reported confidence intervals resample paired 24-hour windows from fixed predictions. The run's selected model is linear, with ridge alpha 10 for the degree-four comparator.
