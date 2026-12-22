"""Refit the Changsha weather-plus-ozone model without calendar covariates."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from compute_changsha_shap_interactions import (
    ATOL, KEYS, RECORD_FIELDS, assert_aligned, model_interactions, sha256,
)
from model_changsha_pm25_ozone import (
    MAX_ROUNDS, OUT as ORIGINAL, ROOT, SEASONS, TEST_START, VALIDATION_WINDOWS,
    design_matrix, error_metrics, grouped_shap, load_records, matrix, tune_and_fit,
    write_csv,
)

import numpy as np
import pandas as pd
import xgboost as xgb


MODEL = 'weather_o3_no_calendar'
REMOVED = ['doy_sin', 'doy_cos', 'elapsed_years']
OUT = ROOT / 'outputs' / 'changsha_shap_refined_20261107' / '无时间特征对照'
SHAP_KEYS = [*KEYS, 'get_season', 'CO3', 'Day_RH']


def run(original, out, threads, batch_rows, source_override=None):
    start_time = perf_counter()
    previous_metadata = original / '建模元数据.json'
    training = json.loads(previous_metadata.read_text(encoding='utf-8'))
    source = source_override or Path(training['source'])
    source_hash = sha256(source)
    if source_hash != training['source_sha256']:
        raise ValueError('Input hash differs from the previous training metadata')
    if training['test_start'] != TEST_START.date().isoformat():
        raise ValueError('Holdout date differs from the previous training metadata')
    data = load_records(source)
    features, specs, groups = design_matrix(data)
    parent_columns = training['models']['weather_o3']['features']
    if parent_columns != specs['weather_o3'] or not set(REMOVED).issubset(parent_columns):
        raise ValueError('The previous weather-plus-ozone feature specification has changed')
    columns = [column for column in parent_columns if column not in REMOVED]

    test_mask = data.Date.ge(TEST_START)
    test = data.loc[test_mask, RECORD_FIELDS].reset_index(drop=True)
    reference_path = original / '测试集逐站逐日预测.csv'
    reference = pd.read_csv(reference_path, parse_dates=['Date'])
    assert_aligned(test, reference)
    if (len(test), test.Date.nunique(), test.Date.max().date().isoformat()) != (
        training['test_records'], training['test_days'], training['test_end']
    ):
        raise ValueError('Holdout counts or dates differ from the previous training metadata')

    print('CALENDAR_SENSITIVITY_TRAINING', len(columns), len(test), flush=True)
    model, params, selected, candidates = tune_and_fit(data, features, columns, MODEL, threads)
    fit_seconds = perf_counter() - start_time
    print('CALENDAR_SENSITIVITY_FIT', selected, 'seconds', fit_seconds, flush=True)
    holdout = matrix(features, data.CPM, test_mask, columns, threads)
    prediction = pd.Series(model.predict(holdout), name=f'pred_{MODEL}')
    shap, grouped_error = grouped_shap(model, holdout, prediction.to_numpy(), columns, groups)
    model.set_param({'nthread': threads, 'device': 'cpu'})
    interactions, diagnostics = model_interactions(
        model, features.loc[test_mask, columns], prediction, shap, threads, batch_rows
    )
    np.testing.assert_allclose(interactions['2Phi_RH_O3'], 2 * interactions['Phi_RH_O3'], rtol=0, atol=0)

    model_dir = out / '模型'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f'{MODEL}.ubj'
    model.save_model(model_path)
    test_prediction = test.copy()
    test_prediction[prediction.name] = prediction
    test_prediction[f'O3_SHAP_{MODEL}'] = shap['O₃']
    metrics = []
    for season in ['全部', *SEASONS]:
        mask = np.ones(len(test), dtype=bool) if season == '全部' else test.get_season.eq(season)
        metrics.append({
            'model': MODEL, 'season': season,
            **error_metrics(test.loc[mask, 'CPM'].to_numpy(dtype=float), prediction.loc[mask]),
        })
    outputs = {
        '测试集逐站逐日预测.csv': test_prediction,
        f'测试集_SHAP_{MODEL}.csv': pd.concat([test[SHAP_KEYS], shap], axis=1),
        '测试集_湿度臭氧SHAP交互.csv': pd.concat([test, interactions.add_prefix(f'{MODEL}_')], axis=1),
        '测试集模型指标.csv': pd.DataFrame(metrics),
        '时间验证调参.csv': pd.DataFrame(candidates),
    }
    for name, table in outputs.items():
        write_csv(table, out / name)

    metadata = {
        'model': MODEL,
        'source': str(source.resolve()),
        'source_sha256': source_hash,
        'reference_training_metadata': str(previous_metadata.resolve()),
        'reference_training_metadata_sha256': sha256(previous_metadata),
        'reference_prediction_sha256': sha256(reference_path),
        'model_path': str(model_path.resolve()),
        'model_sha256': sha256(model_path),
        'output_csv_sha256': {name: sha256(out / name) for name in outputs},
        'features': columns,
        'removed_features': REMOVED,
        'XGBoost': xgb.__version__,
        'parameters': params,
        'selection': selected,
        'test_records': len(test),
        'test_sites': test.Site.nunique(),
        'test_days': test.Date.nunique(),
        'test_start': TEST_START.date().isoformat(),
        'test_end': training['test_end'],
        'key_columns': KEYS,
        'validation_windows_exclusive_end': VALIDATION_WINDOWS,
        'grid': {'max_depth': [3, 5], 'eta': [.035, .07], 'max_rounds': MAX_ROUNDS},
        'fit_seconds': fit_seconds,
        'ordinary_shap_max_additivity_error': grouped_error,
        'interaction_check_atol': ATOL,
        'interaction_batch_rows': batch_rows,
        'interaction_diagnostics': diagnostics,
        'same_day_observed_covariates': True,
        'pollutant_units_and_aggregation_pending': True,
    }
    (out / '无时间特征建模元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('CALENDAR_SENSITIVITY_COMPLETE', metrics[0], diagnostics, str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-rows', type=int, default=512)
    args = parser.parse_args()
    if min(args.threads, args.batch_rows) < 1:
        parser.error('--threads and --batch-rows must be positive')
    run(args.original, args.out, args.threads, args.batch_rows, args.source)
