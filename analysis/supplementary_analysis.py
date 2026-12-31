"""Coefficient conversion and paired elapsed-time block bootstrap."""
import numpy as np
import pandas as pd


def coefficient_table(model, predictors):
    first = model.named_steps['input_scaler']
    second = model.named_steps['feature_scaler']
    linear = model.named_steps['regression']
    if len(linear.coef_) != len(predictors):
        raise ValueError('Original-unit slopes require a linear model.')
    scale = first.scale_ * second.scale_
    center = first.mean_ + first.scale_ * second.mean_
    slopes = linear.coef_ / scale
    return pd.DataFrame({
        'Term': ['Intercept', *predictors],
        'Original_units': [linear.intercept_ - slopes @ center, *slopes],
        'Standardized_inputs': [linear.intercept_, *linear.coef_],
    })


def block_bootstrap(times, observed, predictions, floor=0.1, seed=42, reps=2000):
    """Use the same sampled observations for each fixed model prediction."""
    elapsed = np.asarray(times, dtype='datetime64[ns]').astype('int64')
    duration = pd.Timedelta(hours=24).value
    starts = np.flatnonzero(elapsed + duration <= elapsed[-1] + pd.Timedelta(hours=1).value)
    if not len(starts):
        raise ValueError('The test period must contain at least one complete block window.')
    ends = np.searchsorted(elapsed, elapsed[starts] + duration)
    blocks = [np.arange(start, end) for start, end in zip(starts, ends)]
    y = np.asarray(observed, dtype=float)
    p = {key: np.maximum(0, values) for key, values in predictions.items()}
    contrasts = {'(b) minus (g)': ('b', 'g'), '(c) minus (h)': ('c', 'h'),
                 '(b) minus (c)': ('b', 'c'), '(g) minus (h)': ('g', 'h')}

    def metrics(rows):
        actual = y[rows]
        residual = actual - p['b'][rows]
        rmse = np.mean(residual ** 2) ** 0.5
        eligible = actual >= floor
        values = dict(zip(['R2', 'MAE (kWh)', 'RMSE (kWh)', 'CV(RMSE) (%)',
                           'NMBE (%)', 'MAPE (%)'],
                          [1 - np.mean(residual ** 2) / np.var(actual),
                           np.mean(abs(residual)), rmse, 100 * rmse / actual.mean(),
                           100 * residual.mean() / actual.mean(),
                           100 * np.mean(abs(residual[eligible] / actual[eligible]))]))
        cv = {key: 100 * np.mean((actual - pred[rows]) ** 2) ** 0.5 / actual.mean()
              for key, pred in p.items()}
        values.update({key: cv[a] - cv[b] for key, (a, b) in contrasts.items()})
        values['Interaction: (b-g)-(c-h)'] = values['(b) minus (g)'] - values['(c) minus (h)']
        return values

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        pieces, count = [], 0
        while count < len(y):
            block = blocks[rng.integers(len(blocks))]
            pieces.append(block)
            count += len(block)
        draws.append(metrics(np.concatenate(pieces)[:len(y)]))
    frame = pd.DataFrame(draws)
    estimate = pd.Series(metrics(np.arange(len(y))), name='Estimate')
    interval = pd.concat([estimate, frame.quantile(.025).rename('Lower_95'),
                          frame.quantile(.975).rename('Upper_95')], axis=1)
    return interval.rename_axis('Metric_or_contrast').reset_index()
