# Heat Pump Heating Energy Consumption: Polynomial Regression

This repository contains a Python notebook for modeling residential heat pump heating energy consumption using polynomial regression.

## Contents
- `Heat_Pump_Polynomial_Regression_Improved.ipynb`: analysis workflow.
- `For_Code_New.xlsx`: input dataset.
- `regression_results_improved/`: saved CSV results from the supplied analysis.
- `requirements.txt`: Python dependencies.

## Getting started
Install Python and run the following commands from the repository directory:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open `Heat_Pump_Polynomial_Regression_Improved.ipynb` and run all cells from top to bottom. Keep the Excel file in the same working directory as the notebook. Generated CSV files and figures are written to `regression_results_improved/` and may overwrite existing results.

## Methodology
- Part A: original ratio-filtered protocol, random 80/20 split, polynomial degrees 1–10.
- Part B: heating-operation screening, chronological 60/20/20 split and five-fold blocked cross-validation.
- Final evaluation: nonnegative predictions, error metrics, input ablation and ridge regression comparison.

## Reproducibility
The supplied notebook records NumPy 2.5.3, pandas 3.0.5 and scikit-learn 1.9.1 in its saved output. The dependency list is unpinned; exact environment compatibility has not been verified.

## Data and citation
Dataset redistribution permissions and licensing have not been established in this package. Confirm permission before making the repository public. Publication citation and license information should be added when available.
