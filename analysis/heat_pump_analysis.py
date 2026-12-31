"""CADMUS analysis, reconstructed from the revised report.

Run with: python heat_pump_analysis.py --data For_Code_New.xlsx --output regression_results
All plots are saved under OUTPUT/figures; CSV/LaTeX tables under OUTPUT/tables.
Model selection never receives final-test observations. No report results are hardcoded.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, re, warnings
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
import scipy
from threadpoolctl import threadpool_info
try:
    from .supplementary_analysis import block_bootstrap, coefficient_table
except ImportError:
    from supplementary_analysis import block_bootstrap, coefficient_table
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import r2_score

FEATURES = ['Metered Average Operating Heating Demand .kW',
            'Metered Average Heating Load kwh', 'Average Dry Bulb OAT .F',
            'Average Wind Speed .mph']
TARGET = 'Metered Heating Energy Consumption .kWh'
TIME = '_time'
LABELS = ['Metered Average Operating Heating Demand (kW)',
          'Metered Average Heating Load (kWh)', 'Average Dry Bulb OAT (F)',
          'Average Wind Speed (mph)', 'Metered Heating Energy Consumption (kWh)']

@dataclass
class Config:
    data_file: str = 'For_Code_New.xlsx'
    output_dir: str = 'regression_results'
    sheet_name: str | int = 0
    timestamp_column: str | None = None
    season_start: str = '2020-10-01'
    season_end_exclusive: str = '2021-05-02'
    max_oat: float = 60.0
    cop_limit: float = 6.0
    random_state: int = 42
    part_a_max_degree: int = 10
    part_b_max_degree: int = 8
    cv_splits: int = 5
    cv_gap_records: int = 0
    ridge_alphas: tuple = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    percentage_floor: float = 0.1
    interval_hours: float = 1.0
    run_sensitivity: bool = True
    run_daily: bool = True


def norm(x):
    return re.sub(r'[^a-z0-9]', '', str(x).lower())


class RankControlledLinearRegression(LinearRegression):
    """Dense least squares with the study run's relative singular-value cutoff."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        center = X.mean(axis=0)
        target_mean = y.mean()
        self.coef_, _, self.rank_, self.singular_ = scipy.linalg.lstsq(
            X - center, y - target_mean, cond=1e-6, lapack_driver='gelsd'
        )
        self.intercept_ = target_mean - center @ self.coef_
        self.n_features_in_ = X.shape[1]
        return self


def make_model(degree, alpha=None):
    return Pipeline([('input_scaler', StandardScaler()),
                     ('poly_features', PolynomialFeatures(degree=degree, include_bias=False)),
                     ('feature_scaler', StandardScaler()),
                     ('regression', RankControlledLinearRegression() if alpha is None else Ridge(alpha=alpha))])


def metric_record(y, raw, floor=0.1, clipped=False):
    y = np.asarray(y, float); raw = np.asarray(raw, float)
    if not np.isfinite(y).all() or not np.isfinite(raw).all():
        raise ValueError('Nonfinite target/prediction; failed models must not be silently scored.')
    pred = np.maximum(0, raw) if clipped else raw
    residual = y - pred
    mean = float(np.mean(y)); total = float(np.sum(y))
    high = y >= floor; low = ~high
    pct = 100 * residual[high] / y[high]
    return {'N': len(y), 'R2': float(r2_score(y, pred)),
            'MAE_kWh': float(np.mean(np.abs(residual))),
            'RMSE_kWh': float(np.sqrt(np.mean(residual**2))),
            'CVRMSE_pct': float(100*np.sqrt(np.mean(residual**2))/mean) if mean > 0 else np.nan,
            # Positive means aggregate UNDERprediction, following the report.
            'NMBE_pct': float(100*np.sum(residual)/total) if total > 0 else np.nan,
            'Measured_total_kWh': total, 'Predicted_total_kWh': float(pred.sum()),
            'Raw_negative_count': int((raw < 0).sum()),
            'High_consumption_N': int(high.sum()), 'Low_consumption_N': int(low.sum()),
            'MAPE_high_pct': float(np.mean(abs(pct))) if high.any() else np.nan,
            'Median_APE_high_pct': float(np.median(abs(pct))) if high.any() else np.nan,
            'High_APE_above20_N': int((abs(pct)>20).sum()),
            'High_APE_above50_N': int((abs(pct)>50).sum()),
            'MAE_low_kWh': float(np.mean(abs(residual[low]))) if low.any() else np.nan,
            'Clipped_at_zero': clipped}


def save_figure(fig, stem, root):
    folder = Path(root)/'figures'; folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(folder/f'{stem}.{ext}', dpi=600, bbox_inches='tight')
    plt.close(fig)


def save_table(frame, stem, root):
    folder = Path(root)/'tables'; folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder/f'{stem}.csv', index=False)
    # Small dependency-free LaTeX writer; no pandas Styler/Jinja2 requirement.
    def escape(value):
        if isinstance(value, (float,np.floating)):
            return f'{value:.6g}' if np.isfinite(value) else '--'
        replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
                      '#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}',
                      '^':r'\textasciicircum{}'}
        return ''.join(replacements.get(char,char) for char in str(value))
    lines=[r'\begin{tabular}{'+'l'*len(frame.columns)+'}',r'\toprule',
           ' & '.join(escape(c) for c in frame.columns)+r' \\',r'\midrule']
    lines.extend(' & '.join(escape(v) for v in row)+r' \\' for row in frame.itertuples(index=False,name=None))
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (folder/f'{stem}.tex').write_text('\n'.join(lines)+'\n')


def load_data(cfg):
    path = Path(cfg.data_file).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'Place the actual Excel workbook beside this notebook or set DATA_FILE: {path.resolve()}')
    raw = pd.read_excel(path, sheet_name=cfg.sheet_name)
    lookup = {norm(c): c for c in raw.columns}
    aliases = {FEATURES[0]: ['Metered Average Operating Heating Demand (kW)'],
               FEATURES[1]: ['Metered Average Heating Load (kWh)'],
               FEATURES[2]: ['Average Dry Bulb OAT (F)', 'Average Outdoor Dry Bulb Air Temperature (F)'],
               FEATURES[3]: ['Average Wind Speed (mph)'], TARGET: ['Metered Heating Energy Consumption (kWh)']}
    for wanted in FEATURES+[TARGET]:
        source = next((lookup[norm(k)] for k in [wanted]+aliases.get(wanted, []) if norm(k) in lookup), None)
        if source is None:
            raise KeyError(f'Missing required column {wanted!r}. Available columns: {list(raw.columns)}')
        if source != wanted: raw[wanted] = raw[source]
    timestamp = cfg.timestamp_column
    if timestamp is None:
        timestamp = next((lookup[norm(k)] for k in ['Date Time Local', 'Date/Time (Local)', 'Date/Time Local', 'DateTime']
                          if norm(k) in lookup), None)
    if timestamp not in raw.columns:
        raise KeyError('Timestamp column was not identified. Set timestamp_column to the exact Excel heading.')
    # Preserve workbook ordering for Part A and persistent source identifiers.
    raw['_source_row'] = np.arange(len(raw)) + 2  # Excel row with one header row
    raw['_workbook_index'] = np.arange(len(raw))
    raw[TIME] = pd.to_datetime(raw[timestamp], errors='coerce')
    raw['_elapsed_utc'] = (raw[TIME].dt.tz_localize('America/New_York', ambiguous='infer')
                           .dt.tz_convert('UTC').dt.tz_localize(None))
    for c in FEATURES+[TARGET]: raw[c] = pd.to_numeric(raw[c], errors='coerce')
    with np.errstate(divide='ignore', invalid='ignore'):
        raw['_ratio'] = raw[FEATURES[1]] / raw[TARGET]
    return raw


def screen(raw, cfg, limit=6.0):
    valid_ratio = np.isfinite(raw['_ratio'])
    if limit is not None: valid_ratio &= raw['_ratio'] <= limit
    finite_inputs = np.isfinite(raw[FEATURES+[TARGET]].to_numpy(float)).all(axis=1)
    a = raw.loc[valid_ratio & finite_inputs].copy().reset_index(drop=True)
    a['_part_a_index'] = np.arange(len(a))
    count = [{'Rule': 'Workbook records', 'N': len(raw)},
             {'Rule': 'Removed nonfinite Q/E', 'N': int((~np.isfinite(raw['_ratio'])).sum())},
             {'Rule': 'Removed Q/E above threshold', 'N': int((np.isfinite(raw['_ratio']) & ~valid_ratio).sum())},
             {'Rule': 'Removed missing/nonfinite predictors or response after ratio screen',
              'N': int((valid_ratio & ~finite_inputs).sum())},
             {'Rule': 'Part A retained', 'N': len(a)}]
    # Preserve the original ratio screen for historical comparison, but explicitly
    # audit nonphysical/invalid records before constructing the positive Part B set.
    a['_exclusion'] = ''
    def exclude(mask, label):
        eligible = a['_exclusion'].eq('') & mask
        a.loc[eligible, '_exclusion'] = label
        count.append({'Rule': 'Removed: '+label, 'N': int(eligible.sum())})
    exclude(a[TIME].isna(), 'invalid timestamp')
    exclude((a[TIME] < pd.Timestamp(cfg.season_start)) |
            (a[TIME] >= pd.Timestamp(cfg.season_end_exclusive)) |
            (a[FEATURES[2]] >= cfg.max_oat), 'outside heating season')
    # Zero heating demand is an observed state, not a confirmed standby diagnosis.
    exclude(a[FEATURES[0]] == 0, 'zero operating demand (possible standby)')
    exclude((a[FEATURES[1]] == 0) & (a[FEATURES[0]] > 0),
            'zero delivered heat while operating (possible dropout)')
    exclude((a[TARGET] <= 0) | (a[FEATURES[1]] <= 0) | (a[FEATURES[0]] <= 0),
            'remaining nonpositive operating quantities')
    b = a.loc[a['_exclusion'].eq('')].sort_values('_elapsed_utc', kind='stable').reset_index(drop=True)
    # Preserve both fall-back records in stable workbook order.
    count.append({'Rule': 'Part B retained', 'N': len(b)})
    return a, b, pd.DataFrame(count)


def fit_diagnostics(model):
    lr=model.named_steps['regression']
    if not hasattr(lr, 'singular_'): return {'Rank': np.nan, 'Condition_number': np.nan}
    singular = lr.singular_
    return {'Rank': int(lr.rank_),
            'Condition_number': float(singular[0]/singular[-1]) if singular[-1] > 0 else float('inf')}


def degree_plot(frame, stem, root, cols, zoom=False):
    fig, ax = plt.subplots(figsize=(9,5))
    selected=frame.loc[frame['Degree']<=7] if zoom else frame
    for col in cols: ax.plot(selected.Degree, selected[col], 'o-', label=col.replace('_',' '))
    ax.set(xlabel='Polynomial Degree', ylabel='$R^2$');ax.set_xticks(selected.Degree)
    if zoom: ax.set_ylim(.8,1.)
    ax.grid(alpha=.25);ax.legend();save_figure(fig,stem,root)


def plot_series(times, arrays, labels, ax):
    # Reindex to an hourly grid so removed records/gaps are not bridged by lines.
    for values,label in zip(arrays,labels):
        series=pd.Series(np.asarray(values),index=pd.DatetimeIndex(times))
        grid=series.index.union(pd.date_range(series.index.min(),series.index.max(),freq='h')).sort_values()
        ax.plot(series.reindex(grid).index,series.reindex(grid).values,label=label,lw=.9)


def cv_scores(frame, features, degree, cfg, alpha=None):
    splitter=TimeSeriesSplit(n_splits=cfg.cv_splits, gap=cfg.cv_gap_records)
    records=[]
    for fold,(it,iv) in enumerate(splitter.split(frame),1):
        train=frame.iloc[it];val=frame.iloc[iv]
        assert train[TIME].max() < val[TIME].min()
        row={'Degree':degree,'Alpha':alpha,'Fold':fold,
             'Train_start':str(train[TIME].min()),'Train_end':str(train[TIME].max()),
             'Validation_start':str(val[TIME].min()),'Validation_end':str(val[TIME].max()),
             'Train_N':len(train),'Validation_N':len(val)}
        try:
            model=make_model(degree,alpha).fit(train[features],train[TARGET])
            raw=model.predict(val[features])
            row.update(metric_record(val[TARGET],raw,cfg.percentage_floor,clipped=True))
            row['Status']='ok'
        except (ValueError,np.linalg.LinAlgError,OverflowError) as exc:
            row.update({'Status':f'{type(exc).__name__}: {exc}', 'R2':np.nan})
        records.append(row)
    return pd.DataFrame(records)


def extreme_tables(a, raw_pred, train_indices, root):
    actual=a[TARGET].to_numpy();pct=np.full(len(a),np.nan)
    np.divide(100*(actual-raw_pred),actual,out=pct,where=actual!=0)
    # Physical input check makes positive/negative percentage sign meaningful.
    for title,mask in [('underprediction',(actual-raw_pred)>0),('overprediction',(actual-raw_pred)<0)]:
        candidates=np.flatnonzero(mask & np.isfinite(pct) & (actual>0))
        if not len(candidates):continue
        peak=int(candidates[np.argmax(abs(pct[candidates]))]);indices=np.arange(max(0,peak-1),min(len(a),peak+2))
        subset=a.iloc[indices].copy()
        for name,values in [('Predicted_kWh',raw_pred[indices]),('Signed_residual_pct',pct[indices])]:subset[name]=values
        subset['Split']=['training' if i in train_indices else 'random-split validation' for i in indices]
        subset['Maximum_error']=indices==peak
        save_table(subset, f'part_a_max_{title}_neighbor_records',root)
        # Paper-style transposed table rendered to a separate figure.
        lookup={norm(c):c for c in subset.columns}
        specs=[('Date Time Local',[TIME]),
               ('Average Dry Bulb OAT (F)',[FEATURES[2]]),
               ('Average Wind Speed (mph)',[FEATURES[3]]),
               ('Winter Weather Parameter',['Winter Weather Parameter']),
               ('Metered Heating Energy Consumption (kWh)',[TARGET]),
               ('Metered Average Operating Heating Demand (kW)',[FEATURES[0]]),
               ('Metered Average Heating Load (Btu/hr)',['Metered Average Heating Load .Btu.hr']),
               ('Metered Average Heating Load (kWh)',[FEATURES[1]]),
               ('Heating Performance (COP)',['Heating Performance .COP','Heating Performance (COP)'])]
        data={}
        for label,aliases in specs:
            source=next((lookup[norm(c)] for c in aliases if norm(c) in lookup),None)
            data[label]=subset[source].tolist() if source else ['Not available']*len(subset)
        tab=pd.DataFrame(data,index=indices).T
        fmt=lambda x:f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x)
        fig,ax=plt.subplots(figsize=(13,5));ax.axis('off')
        artist=ax.table(cellText=[[fmt(v) for v in row] for row in tab.values],
                        rowLabels=[str(c) for c in tab.index],colLabels=[str(i) for i in indices],
                        cellLoc='center',loc='center',colWidths=[.18]*len(indices))
        artist.auto_set_font_size(False);artist.set_fontsize(7);artist.scale(1,1.5)
        peak_col=int(np.flatnonzero(indices==peak)[0])
        for row in range(len(tab)+1):artist[(row,peak_col)].set_facecolor('#fff2cc')
        ax.set_title(f'Part A: maximum percentage {title}; retained index {peak}')
        save_figure(fig,f'part_a_max_{title}_table',root)


def run_analysis(cfg):
    root=Path(cfg.output_dir).expanduser().resolve()
    for folder in ['figures','tables','data']: (root/folder).mkdir(parents=True,exist_ok=True)
    raw=load_data(cfg);a,b,counts=screen(raw,cfg,cfg.cop_limit)
    if len(a)<20 or len(b)<max(60,cfg.cv_splits*10):raise ValueError('Too few retained observations for the configured analysis.')
    save_table(counts,'screening_counts',root)
    a.to_csv(root/'data'/'part_a_records_and_exclusions.csv',index=False)
    b.to_csv(root/'data'/'part_b_heating_operation_records.csv',index=False)
    summary={'Config':asdict(cfg),'Workbook_sha256':hashlib.sha256(Path(cfg.data_file).expanduser().read_bytes()).hexdigest(),
             'Versions':{'Python':platform.python_version(),'NumPy':np.__version__,'pandas':pd.__version__,
                         'SciPy':scipy.__version__,'BLAS':threadpool_info(),'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__},
             'Protocol':'Part A historical random split; Part B forward CV on development only; final test excluded from tuning',
             'Supplied_PDF_scores_used_for_computation':False}
    dt=raw['_elapsed_utc'].sort_values().diff().dt.total_seconds()/3600
    summary['Timestamp_audit']={'Invalid_N':int(raw[TIME].isna().sum()),
        'Repeated_N':int(raw[TIME].dropna().duplicated().sum()),'Transitions_N':int(dt.notna().sum()),
        'Exactly_one_hour_N':int(np.isclose(dt.dropna(),1).sum()),'Gaps_over_one_hour_N':int((dt>1).sum())}
    # Optional audit, not an identity imposed in the fitting code.
    system=next((c for c in raw.columns if norm(c)==norm('Metered Average System Heating Demand .kW')),None)
    if system:
        diff=abs(pd.to_numeric(raw[system],errors='coerce')*cfg.interval_hours-raw[TARGET])
        summary['System_demand_energy_median_abs_difference_kWh']=float(diff.median())
    corr=b[FEATURES+[TARGET]].corr()
    save_table(corr.reset_index(),'part_b_correlation',root)
    fig,ax=plt.subplots(figsize=(10,7));im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm')
    short=['Operating heating demand','Heating load','Outdoor temperature','Wind speed','Heating consumption']
    ax.set_xticks(range(5),short,rotation=45,ha='right');ax.set_yticks(range(5),short)
    for i in range(5):
        for j in range(5):ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',color='black')
    fig.colorbar(im,ax=ax);save_figure(fig,'fig01_correlation',root)
    # Part A retains unclipped fits and exact random split for historical scores.
    ia,it=train_test_split(np.arange(len(a)),test_size=.2,random_state=cfg.random_state)
    part_a_models={};records=[]
    for degree in range(1,cfg.part_a_max_degree+1):
        model=make_model(degree).fit(a.iloc[ia][FEATURES],a.iloc[ia][TARGET]);part_a_models[degree]=model
        row={'Degree':degree,'Features':model.named_steps['poly_features'].n_output_features_,**fit_diagnostics(model)}
        for key,indices in [('Training_R2',ia),('Random_split_validation_R2',it),('Total_R2',np.arange(len(a)))]:
            row[key]=r2_score(a.iloc[indices][TARGET],model.predict(a.iloc[indices][FEATURES]))
        records.append(row)
    part_a=pd.DataFrame(records);save_table(part_a,'part_a_degree_comparison',root)
    degree_plot(part_a,'fig02_degree_full',root,['Training_R2','Random_split_validation_R2','Total_R2'])
    degree_plot(part_a,'fig03_degree_zoom',root,['Training_R2','Random_split_validation_R2','Total_R2'],True)
    fig,ax=plt.subplots(figsize=(9,4));ax.semilogy(part_a.Degree,part_a.Condition_number,'o-')
    deficient=part_a.loc[part_a.Rank < part_a.Features]
    ax.scatter(deficient.Degree,deficient.Condition_number,marker='o',facecolor='white',
               edgecolor='red',zorder=3,label='Rank deficient')
    if not deficient.empty:
        ax.legend()
    ax.set(xlabel='Polynomial Degree',ylabel='Condition number');ax.grid(alpha=.25)
    save_figure(fig,'fig04_conditioning',root)
    model4=part_a_models.get(4,part_a_models[max(part_a_models)]);pred_a=model4.predict(a[FEATURES])
    pct=100*(a[TARGET].to_numpy()-pred_a)/a[TARGET].to_numpy()
    fig,ax=plt.subplots(figsize=(11,4));ax.plot(a['_part_a_index'],pct,lw=.7);ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Filtered dataset index',ylabel='Signed residual (%)')
    save_figure(fig,'fig05_part_a_percent_residual',root)
    high=abs(pct)>50
    summary['Part_A']={'Best_random_split_degree':int(part_a.loc[part_a.Random_split_validation_R2.idxmax(),'Degree']),
                      'Extreme_pct_N':int(high.sum()),'Negative_prediction_N':int((pred_a<0).sum()),
                      'Extreme_pct_removed_from_B_N':int((high & a['_exclusion'].ne('')).sum())}
    extreme_tables(a,pred_a,set(ia),root)
    # Extra degree-by-degree diagnostics; every output goes to figures/.
    for degree,model in part_a_models.items():
        pred=model.predict(a[FEATURES]);res=a[TARGET].to_numpy()-pred
        fig,axs=plt.subplots(1,2,figsize=(12,4));axs[0].plot(a[TARGET].values,label='Actual');axs[0].plot(pred,label='Predicted',alpha=.7);axs[0].legend();axs[0].set(xlabel='Dataset index',ylabel='kWh')
        axs[1].plot(abs(res));axs[1].set(xlabel='Dataset index',ylabel='Absolute error (kWh)')
        save_figure(fig,f'part_a_degree_{degree:02d}_diagnostics',root)
    # Partition BEFORE any Part B tuning. First 80% is development, last 20% final test.
    n=len(b);ntrain=int(.6*n);ndev=int(.8*n)
    train=b.iloc[:ntrain];validation=b.iloc[ntrain:ndev];dev=b.iloc[:ndev];test=b.iloc[ndev:]
    assert dev[TIME].max()<test[TIME].min()
    split_rows=[]
    for name,frame in [('training',train),('validation',validation),('development',dev),('test',test)]:
        split_rows.append({'Split':name,'N':len(frame),'Start':str(frame[TIME].min()),'End':str(frame[TIME].max())})
    save_table(pd.DataFrame(split_rows),'part_b_split_dates',root)
    folds=[];part_b=[]
    for degree in range(1,cfg.part_b_max_degree+1):
        print(f'Part B degree {degree}: development-only forward validation',flush=True)
        cv=cv_scores(dev,FEATURES,degree,cfg);folds.append(cv)
        row={'Degree':degree,'Features':int(PolynomialFeatures(degree,include_bias=False).fit(np.zeros((1,4))).n_output_features_),
             'CV_R2_mean':float(cv.R2.mean()) if cv.Status.eq('ok').all() else np.nan,
             'CV_R2_sd':float(cv.R2.std(ddof=1)) if cv.Status.eq('ok').all() else np.nan,
             'Failed_folds':int(cv.Status.ne('ok').sum())}
        try:
            model=make_model(degree).fit(train[FEATURES],train[TARGET]);row.update(fit_diagnostics(model))
            row['Training_R2']=r2_score(train[TARGET],model.predict(train[FEATURES]))
            row['Validation_R2']=metric_record(validation[TARGET],model.predict(validation[FEATURES]),clipped=True)['R2']
        except (ValueError,np.linalg.LinAlgError,OverflowError):row.update({'Training_R2':np.nan,'Validation_R2':np.nan})
        part_b.append(row)
    cv_all=pd.concat(folds,ignore_index=True);save_table(cv_all,'part_b_cv_fold_audit',root)
    assert pd.to_datetime(cv_all.Validation_end).max()<test[TIME].min()
    part_b=pd.DataFrame(part_b);eligible=part_b.loc[part_b.Failed_folds.eq(0)&np.isfinite(part_b.CV_R2_mean)]
    if eligible.empty:raise RuntimeError('No degree completed all forward-validation folds.')
    chosen=int(eligible.sort_values(['CV_R2_mean','Degree'],ascending=[False,True]).iloc[0].Degree)
    save_table(part_b,'part_b_degree_comparison',root)
    fig,ax=plt.subplots(figsize=(9,5));ax.plot(part_b.Degree,part_b.Training_R2,'o-',label='Training');ax.plot(part_b.Degree,part_b.Validation_R2,'s-',label='Validation')
    ax.errorbar(part_b.Degree,part_b.CV_R2_mean,yerr=part_b.CV_R2_sd,fmt='^-',capsize=3,label='Development forward CV')
    ax.axvline(chosen,color='gray',ls='--');ax.set(xlabel='Polynomial Degree',ylabel='$R^2$',ylim=(.8,1),title='Restricted R-squared range; complete values in CSV');ax.legend();ax.grid(alpha=.25)
    save_figure(fig,'fig06_part_b_degree_selection',root)
    # Tune ridge on exactly the same development-only folds.
    ridge_scores=[]
    for alpha in cfg.ridge_alphas:
        cv=cv_scores(dev,FEATURES,4,cfg,alpha)
        ridge_scores.append({'Alpha':alpha,'CV_R2_mean':cv.R2.mean() if cv.Status.eq('ok').all() else np.nan})
    ridge_scores=pd.DataFrame(ridge_scores);save_table(ridge_scores,'ridge_alpha_selection',root)
    valid=ridge_scores.dropna()
    if valid.empty:raise RuntimeError('No ridge alpha completed the validation folds.')
    alpha=float(valid.sort_values(['CV_R2_mean','Alpha'],ascending=[False,True]).iloc[0].Alpha)
    comparators=[('selected_polynomial',FEATURES,chosen,None),('degree4_reference',FEATURES,4,None),
                 ('ridge_degree4_reference',FEATURES,4,alpha),('no_operating_demand_linear',FEATURES[1:],1,None),
                 ('weather_only_linear',FEATURES[2:],1,None),
                 ('ratio_screened_linear',FEATURES,1,None),('ratio_screened_degree4',FEATURES,4,None)]
    results=[];selected_raw=None
    # Random protocol and chronological protocol have different data populations.
    a_validation=a.iloc[it]
    raw_a_validation=model4.predict(a_validation[FEATURES])
    base=metric_record(a_validation[TARGET],raw_a_validation,cfg.percentage_floor,True)
    summary['Part_A']['Random_validation_APE_above50_N']=int(
        (np.abs(1-raw_a_validation/a_validation[TARGET].to_numpy())>.5).sum()
    )
    results.append({'Design':'part_a_random_degree4','Inputs':'all_four',**base})
    models={}; predictions={}
    ratio_dev=a.loc[a[TIME]<test[TIME].min()]
    for name,features,degree,alpha_i in comparators:
        fitting_data=ratio_dev if name.startswith('ratio_screened') else dev
        model=make_model(degree,alpha_i).fit(fitting_data[features],fitting_data[TARGET]);models[name]=model
        pred=model.predict(test[features]);predictions[name]=pred;results.append({'Design':name,'Inputs':','.join(features),
             'Degree':degree,'Alpha':alpha_i,**metric_record(test[TARGET],pred,cfg.percentage_floor,True)})
        if name=='selected_polynomial': selected_raw=pred
    if chosen == 1:
        save_table(coefficient_table(models['selected_polynomial'],FEATURES),'selected_model_coefficients',root)
    else:
        raise RuntimeError('The manuscript coefficient table assumes a selected linear model. Check the workbook and environment.')
    paired = {key: predictions[name] for key,name in zip('bcgh',[
        'selected_polynomial','degree4_reference','ratio_screened_linear','ratio_screened_degree4'])}
    save_table(block_bootstrap(test['_elapsed_utc'],test[TARGET],paired,cfg.percentage_floor,cfg.random_state),
               'paired_bootstrap_intervals',root)
    comparison=pd.DataFrame(results);save_table(comparison,'test_comparison',root)
    summary['Part_B']={'Selected_degree':chosen,'Selected_ridge_alpha':alpha,'Final_test_used_in_selection':False,
                      'Split_dates':split_rows,'Selected_test_metrics':results[1]}
    pred=np.maximum(0,selected_raw);actual=test[TARGET].values
    out=test[[TIME,'_source_row','_part_a_index',TARGET]].copy();out['Predicted_raw_kWh']=selected_raw;out['Predicted_kWh']=pred;out['Residual_kWh']=actual-pred
    for name, values in predictions.items():
        out[name]=np.maximum(0,values)
    out.to_csv(root/'data'/'test_predictions.csv',index=False)
    summary['Part_B']['Residual_lag1_retained_records']=float(pd.Series(actual-pred).autocorr())
    summary['Part_B']['All_test_APE_above50_N']=int((np.abs((actual-pred)/actual)>.5).sum())
    fig,ax=plt.subplots(figsize=(6,6));ax.scatter(actual,pred,s=14,alpha=.6);lo=min(0,actual.min(),pred.min());hi=max(actual.max(),pred.max());ax.plot([lo,hi],[lo,hi],'k--');ax.set(xlabel='Actual heating consumption (kWh)',ylabel='Predicted heating consumption (kWh)',title=f'Degree {chosen}: chronological test only')
    save_figure(fig,'fig07_test_scatter',root)
    fig,ax=plt.subplots(figsize=(12,4));plot_series(test[TIME],[actual,pred],['Actual','Predicted'],ax);ax.set(ylabel='Heating consumption (kWh)',xlabel='Local timestamp');ax.legend();fig.autofmt_xdate();save_figure(fig,'fig08_test_timeseries',root)
    fig,axs=plt.subplots(2,1,figsize=(12,6),sharex=True);plot_series(test[TIME],[actual-pred],['Residual'],axs[0]);axs[0].set_ylabel('Residual (kWh)')
    pct=np.full(len(actual),np.nan);mask=actual>=cfg.percentage_floor;pct[mask]=100*(actual[mask]-pred[mask])/actual[mask]
    plot_series(test[TIME],[pct],['Residual'],axs[1]);axs[1].set_ylabel('Residual (%)');axs[1].set_xlabel('Local timestamp')
    for ax in axs:ax.axhline(0,color='gray',ls='--');ax.grid(alpha=.2)
    fig.autofmt_xdate();save_figure(fig,'fig09_test_residuals',root)
    if cfg.run_sensitivity:
        # Fixed baseline test cohort and fixed selected degree; this is post-hoc
        # robustness reporting, never a reason to choose a threshold from test scores.
        rows=[]
        for limit in [5.,6.,8.,None]:
            _,variant,_=screen(raw,cfg,limit)
            variant_dev=variant.loc[variant[TIME]<test[TIME].min()]
            model=make_model(chosen).fit(variant_dev[FEATURES],variant_dev[TARGET])
            rows.append({'COP_limit':'none' if limit is None else limit,'Development_N':len(variant_dev),
                         **metric_record(test[TARGET],model.predict(test[FEATURES]),cfg.percentage_floor,True)})
        save_table(pd.DataFrame(rows),'posthoc_cop_sensitivity_fixed_test_cohort',root)
    if cfg.run_daily:
        # Use ratio-screened source records; only complete 24-hour days, no imputed
        # missing hours. This intentionally differs from summing screened hours.
        day=a.loc[a[TIME].notna()].sort_values(TIME).copy();day['_date']=day[TIME].dt.floor('D')
        daily=day.groupby('_date').agg(E=(TARGET,'sum'),OAT=(FEATURES[2],'mean'),Wind=(FEATURES[3],'mean'),N=(TARGET,'size'),Unique_hours=(TIME,'nunique'))
        daily=daily.loc[daily.N.eq(24) & daily.Unique_hours.eq(24)].copy()
        cut=test[TIME].min().floor('D');dtrain=daily.loc[daily.index<cut];dtest=daily.loc[(daily.index>=cut) & (daily.index<=test[TIME].max().floor('D'))]
        if len(dtrain)>10 and len(dtest)>1:
            model=make_model(1).fit(dtrain[['OAT','Wind']],dtrain.E)
            save_table(pd.DataFrame([{'Design':'complete_day_weather_linear',**metric_record(dtest.E,model.predict(dtest[['OAT','Wind']]),clipped=True)}]),'daily_weather_only',root)
        else: summary['Daily_note']='Not enough complete 24-hour days; daily model not scored.'
    def json_safe(v):
        if isinstance(v, dict): return {str(k): json_safe(x) for k,x in v.items()}
        if isinstance(v, (list,tuple)): return [json_safe(x) for x in v]
        if isinstance(v, (float,np.floating)) and not np.isfinite(v): return None
        if isinstance(v, np.integer): return int(v)
        return v
    summary=json_safe(summary)
    (root/'run_manifest.json').write_text(json.dumps(summary,indent=2,default=str,allow_nan=False))
    print(f'Completed. Selected degree={chosen}. Figures: {root / "figures"}',flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='For_Code_New.xlsx');parser.add_argument('--output',default='regression_results')
    parser.add_argument('--timestamp-column',default=None)
    args=parser.parse_args()
    run_analysis(Config(data_file=args.data,output_dir=args.output,timestamp_column=args.timestamp_column))

if __name__=='__main__': main()
