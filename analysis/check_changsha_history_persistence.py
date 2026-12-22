"""Compare history XGBoost with fixed calendar-aligned persistence baselines."""

import argparse
import json
from pathlib import Path

from model_changsha_pm25_ozone import SOURCE, load_records, write_csv
from test_changsha_history_features import OUT as HISTORY, digest, write_json
from validate_changsha_models_extended import contexts, metrics, period

import numpy as np
import pandas as pd


KEYS = ['source_excel_row', 'Date', 'Site']
MODELS = ['pollutant_history', 'persistence', 'history_mean']


def run(history):
    metadata = json.loads((history / '历史模型计算元数据.json').read_text(encoding='utf-8'))
    if digest(SOURCE) != metadata['source_sha256']:
        raise ValueError('The original source differs from the history-model input')
    source = load_records(SOURCE)
    prediction_path = history / '历史模型年度OOF逐站日预测.csv'
    if digest(prediction_path) != metadata['output_sha256'][prediction_path.name]:
        raise ValueError('History-model OOF predictions have changed')
    reference = pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    audit_path = history / '历史特征来源日期审计.csv'
    if digest(audit_path) != metadata['history_audit_sha256']:
        raise ValueError('Historical source-date audit has changed')
    audit = pd.read_csv(audit_path, parse_dates=['Date', 'lag1_observed_date'])
    pd.testing.assert_frame_equal(audit[KEYS], source[KEYS])
    lag = pd.DataFrame(index=source.index, columns=['observed_PM_lag1', 'observed_PM_mean_prev3'], dtype=float)
    calendar = pd.date_range(source.Date.min(), source.Date.max())
    for _, part in source.groupby('Site', sort=True):
        previous = part.set_index('Date').CPM.reindex(calendar).shift(1)
        lag.loc[part.index, 'observed_PM_lag1'] = previous.reindex(part.Date).to_numpy()
        lag.loc[part.index, 'observed_PM_mean_prev3'] = previous.rolling(
            3, min_periods=3
        ).mean().reindex(part.Date).to_numpy()
    expected = source.Date.ge('2018-03-01') & source.Date.lt('2025-03-01')
    data = source.loc[expected].copy()
    pd.testing.assert_frame_equal(data[KEYS].reset_index(drop=True), reference[KEYS])
    for column in lag:
        data[column] = lag.loc[expected, column]
    data['outer_year'] = reference.outer_year.to_numpy()
    data['pred_pollutant_history'] = reference.pred_pollutant_history.to_numpy()
    data['lag1_source_date'] = audit.loc[expected, 'lag1_observed_date']
    data['lag1_source_excel_row'] = audit.loc[expected, 'lag1_source_excel_row']
    data['history3_source_rows_newest_to_oldest'] = audit.loc[
        expected, 'prior3_source_rows_newest_to_oldest'
    ]
    fallback_columns = ['fallback_train_median', 'fallback_train_n',
                        'fallback_train_first_date', 'fallback_train_last_date']
    data['fallback_train_median'] = np.nan
    data['fallback_train_n'] = np.nan
    data['fallback_train_first_date'] = pd.NaT
    data['fallback_train_last_date'] = pd.NaT
    for year, part in data.groupby('outer_year', sort=True):
        start, _ = period(year)
        train = source.loc[source.Date.lt(start)]
        medians = train.groupby(['Site', 'get_season']).agg(
            fallback_train_median=('CPM', 'median'), fallback_train_n=('CPM', 'size'),
            fallback_train_first_date=('Date', 'min'), fallback_train_last_date=('Date', 'max')
        )
        aligned = part[['Site', 'get_season']].join(medians, on=['Site', 'get_season'])
        if aligned.fallback_train_median.isna().any() or not aligned.fallback_train_last_date.lt(start).all():
            raise ValueError('Fallback requires a strictly earlier training Site-season reference')
        for column in fallback_columns:
            data.loc[part.index, column] = aligned[column]
    data['fallback_train_n'] = data.fallback_train_n.astype(int)
    data['lag1_available'] = data.observed_PM_lag1.notna()
    data['history3_available'] = data.observed_PM_mean_prev3.notna()
    data['pred_persistence'] = data.observed_PM_lag1.fillna(data.fallback_train_median)
    data['pred_history_mean'] = data.observed_PM_mean_prev3.fillna(
        data.observed_PM_lag1
    ).fillna(data.fallback_train_median)
    data['persistence_fallback_to_train_median'] = ~data.lag1_available
    data['history_mean_fallback_to_lag1'] = ~data.history3_available & data.lag1_available
    data['history_mean_fallback_to_train_median'] = ~data.history3_available & ~data.lag1_available
    data['persistence_source'] = np.where(
        data.lag1_available, 'previous_calendar_day_observation', 'outer_train_site_season_median'
    )
    data['history_mean_source'] = np.select([
        data.history3_available, data.lag1_available,
    ], ['complete_three_previous_calendar_days', 'previous_calendar_day_fallback'],
        default='outer_train_site_season_median_fallback')
    data['history3_expected_start'] = data.Date - pd.Timedelta(days=3)
    data['history3_expected_end'] = data.Date - pd.Timedelta(days=1)
    if not data.loc[data.lag1_available, 'lag1_source_date'].eq(
        data.loc[data.lag1_available, 'Date'] - pd.Timedelta(days=1)
    ).all():
        raise ValueError('Persistence must use the immediately preceding calendar date')
    if len(data) != 24974 or data[['pred_' + name for name in MODELS]].isna().any().any():
        raise ValueError('Persistence comparisons must retain all 24,974 original OOF rows')
    keep = [
        *KEYS, 'outer_year', 'custom_year', 'get_season', 'Kmeans_cluster', 'Regime_code',
        'CPM', 'CO3', 'pred_pollutant_history', 'pred_persistence', 'pred_history_mean',
        'lag1_available', 'history3_available', 'observed_PM_lag1', 'observed_PM_mean_prev3',
        'lag1_source_date', 'lag1_source_excel_row', 'history3_expected_start', 'history3_expected_end',
        'history3_source_rows_newest_to_oldest', *fallback_columns,
        'persistence_fallback_to_train_median', 'history_mean_fallback_to_lag1',
        'history_mean_fallback_to_train_median', 'persistence_source', 'history_mean_source',
    ]
    data = data[keep].reset_index(drop=True)
    baseline_path = history / '历史持久性基线.csv'
    write_csv(data, baseline_path)
    print('HISTORY_PERSISTENCE_BASELINES_READY', str(baseline_path), flush=True)
    rows = []
    for sample, mask in [('all_OOF', np.ones(len(data), dtype=bool)),
                         ('lag1_available_only', data.lag1_available.to_numpy())]:
        for identity, part in contexts(data.loc[mask]):
            for model in MODELS:
                rows.append({
                    'sample': sample, **identity, 'model': model, 'n_records': len(part),
                    'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                    **metrics(part.CPM.to_numpy(), part['pred_' + model].to_numpy()),
                })
    scores = pd.DataFrame(rows)
    score_path = history / '历史持久性同样本指标.csv'
    write_csv(scores, score_path)
    result = {
        'source_sha256': digest(SOURCE), 'history_OOF_sha256': digest(prediction_path),
        'history_source_audit_sha256': digest(audit_path), 'records': len(data),
        'lag1_available_records': int(data.lag1_available.sum()),
        'complete_prior3_records': int(data.history3_available.sum()),
        'persistence_fallback_records': int(data.persistence_fallback_to_train_median.sum()),
        'history_mean_lag1_fallback_records': int(data.history_mean_fallback_to_lag1.sum()),
        'history_mean_train_median_fallback_records': int(data.history_mean_fallback_to_train_median.sum()),
        'protocol': 'Daily rolling observed history. Lag1 is the actual preceding calendar-date PM. '
                    'The three-day mean requires all three previous calendar observations. Missing values '
                    'fall back in the declared order, with Site-season medians fitted to strictly earlier '
                    'outer training records. All OOF rows are retained.',
        'baseline_parameters_tuned': False, 'new_model_fits': 0,
        'output_sha256': {baseline_path.name: digest(baseline_path), score_path.name: digest(score_path)},
        'script_sha256': digest(Path(__file__)),
    }
    write_json(history / '历史持久性基线元数据.json', result)
    print('HISTORY_PERSISTENCE_COMPLETE', scores.loc[
        scores.scope.eq('pooled') & scores.group_type.eq('overall')
    ].to_dict('records'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=HISTORY)
    args = parser.parse_args()
    run(args.history)
