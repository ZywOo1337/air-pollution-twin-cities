"""Read-only replay of the completed 45-column fixed-route ablation."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '1')
from pathlib import Path
import datetime
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import train_changsha_weather_optimization_v3 as main

BASE = main.ROOT / 'outputs/changsha_optimization_20261112'
OUT = BASE / '春节消融'
REMOVED = ['cny_relative_day', 'cny_eve', 'cny_day0', 'cny_week0_6']
KEYS = ['source_excel_row', 'Site', 'Date']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def table(path):
    return pd.read_csv(path, parse_dates=['Date'], float_precision='round_trip')


def check_hashes(folder, record, key):
    for name, expected in record[key].items():
        assert sha(folder / name) == expected, str(folder / name)


def audit_fold(data, features, setting, year, target, signature, main_signature):
    folder = OUT / '逐外年' / str(year) / target
    original = BASE / '模型训练/逐外年' / str(year) / target
    seal = read(folder / '完成校验.json')
    original_seal = read(original / '完成校验.json')
    assert seal['signature'] == signature and original_seal['signature'] == main_signature
    assert seal['main_checkpoint_sha256'] == sha(original / '完成校验.json')
    check_hashes(folder, seal, 'artifact_sha256')
    check_hashes(original, original_seal, 'artifact_sha256')
    meta = read(folder / '模型与固定选择元数据.json')
    old = read(original / '模型与训练参数.json')
    assert meta['main_metadata_sha256'] == sha(original / '模型与训练参数.json')
    assert meta['main_checkpoint_sha256'] == sha(original / '完成校验.json')
    assert meta['selection_repeated_or_changed'] is False
    assert meta['features'] == list(features) and len(meta['features']) == 45
    trend = [c for c in setting['trend_features'] if c not in REMOVED]
    residual = [c for c in setting['residual_features'] if c not in REMOVED]
    assert meta['trend_features'] == trend and len(trend) == 17
    assert meta['residual_features'] == residual and len(residual) == 30
    assert len(meta['groups']) == 25 and '春节相位' not in meta['groups']
    assert sorted(sum(meta['groups'].values(), [])) == sorted(features)
    assert meta['routes'] == {name: old['routes'][name] for name in ['global', 'season_gate']}
    assert seal['counts'] == meta['counts']
    assert meta['counts']['tail_outer_XGB_fits'] == 0
    test = data.custom_year.eq(year)
    part = data.loc[test].reset_index(drop=True)
    design = features.loc[test].reset_index(drop=True)
    predictions = table(folder / 'OOF_春节消融预测.csv')
    with_cny = table(original / 'OOF预测.csv')
    pd.testing.assert_frame_equal(predictions[KEYS], part[KEYS])
    pd.testing.assert_frame_equal(predictions[KEYS], with_cny[KEYS])
    np.testing.assert_array_equal(predictions.target_value, part[target])
    assert seal['n_test'] == len(part)
    wanted = {meta['routes']['global'], *meta['routes']['season_gate'].values()}
    assert set(meta['pipelines']) == wanted
    native = {}
    tree_count = 0
    ridge_paths = set()
    dims = []
    for key, descriptor in meta['pipelines'].items():
        old_descriptor = old['pipelines'][key]
        assert descriptor['original_main_pipeline'] == old_descriptor
        assert descriptor['factor'] == 1 and descriptor['raw_prediction_clipped'] is False
        for name in ['candidate_id', 'family', 'policy', 'alpha', 'rounds', 'depth', 'child',
                     'n_training', 'n_test', 'training_first', 'training_last', 'test_first', 'test_last']:
            assert descriptor[name] == old_descriptor[name], (year, target, key, name)
        for name in ['weight_mean', 'weight_min', 'weight_max', 'weight_effective_n']:
            np.testing.assert_allclose(descriptor[name], old_descriptor[name], rtol=0, atol=1e-8)
        train, weights = main.select_training(data, main.period(year)[0], descriptor['policy'])
        assert int(train.sum()) == descriptor['n_training']
        assert data.loc[train, 'Date'].max() < part.Date.min()
        expected_keys = hashlib.sha256(pd.util.hash_pandas_object(
            data.loc[train, KEYS], index=False).to_numpy().tobytes()).hexdigest()
        assert descriptor['training_keys_sha256'] == expected_keys
        prediction = np.zeros(len(part), dtype=float)
        ridge_dim = 0
        tree_dim = 0
        if descriptor['ridge_model_path']:
            path = Path(descriptor['ridge_model_path'])
            assert path.resolve().parent == (folder / 'models').resolve()
            ridge = joblib.load(path)
            assert ridge['feature_names'] == trend
            ridge_dim = int(ridge['ridge'].n_features_in_)
            assert ridge_dim == int(ridge['scaler'].n_features_in_) == 17
            prediction += ridge['ridge'].predict(ridge['scaler'].transform(design[trend].astype(np.float64)))
            ridge_paths.add(str(path))
        if descriptor['model_path']:
            path = Path(descriptor['model_path'])
            assert path.resolve().parent == (folder / 'models').resolve()
            booster = xgb.Booster()
            booster.load_model(path)
            booster.set_param({'nthread': 1})
            columns = list(features) if descriptor['family'] == 'direct' else residual
            assert descriptor['tree_features'] == booster.feature_names == columns
            tree_dim = booster.num_features()
            assert tree_dim == (45 if descriptor['family'] == 'direct' else 30)
            assert booster.num_boosted_rounds() == int(descriptor['rounds'])
            prediction += booster.predict(xgb.DMatrix(design[columns], nthread=1)).astype(float)
            tree_count += 1
        native[key] = prediction
        dims.append({'pipeline': key, 'family': descriptor['family'], 'tree_dim': tree_dim, 'ridge_dim': ridge_dim})
    assert tree_count == meta['counts']['outer_XGB_fits']
    assert len(ridge_paths) == meta['counts']['outer_Ridge_fits']
    max_error = 0.0
    for route in ['global', 'season_gate']:
        expected = (np.repeat(meta['routes']['global'], len(part)) if route == 'global'
                    else np.array([meta['routes']['season_gate'][s] for s in part.get_season]))
        np.testing.assert_array_equal(predictions['route_' + route], expected)
        replay = np.array([native[key][i] for i, key in enumerate(expected)])
        error = float(np.max(np.abs(replay - predictions[f'pred_{route}_no_CNY'])))
        assert error < 1e-7, error
        max_error = max(max_error, error)
        np.testing.assert_array_equal(predictions[f'pred_{route}_with_CNY'], with_cny['pred_' + route])
    return {'year': year, 'target': target, 'n_records': len(part), 'actual_model_dimensions': dims,
            'training_key_hashes_checked': True, 'fixed_routes_identical': True,
            'verified_original_fit_counts': meta['counts'],
            'max_all_row_native_prediction_error': max_error,
            'checkpoint_sha256': sha(folder / '完成校验.json')}


def run():
    done = OUT / '独立真实产物QA_20261113.json'
    assert not done.exists(), 'Preserve completed independent QA.'
    meta = read(OUT / '春节固定选择消融计算元数据.json')
    assert meta['completed_folds'] == 14 and meta['additional_inner_fits'] == 0
    assert meta['selection_repeated_or_changed'] is False and meta['raw_prediction_clipped'] is False
    protocol = read(OUT / '运行协议.json')
    assert protocol['signature'] == meta['signature']
    assert sha(main.__file__) == meta['main_script_sha256'] == protocol['main_script_sha256']
    assert sha(main.ROOT / 'analysis/ablate_changsha_cny_fixed_routes.py') == meta['script_sha256'] == protocol['script_sha256_at_start']
    assert sha(main.SOURCE) == meta['source_sha256'] == protocol['source_sha256']
    assert sha(main.CNY_TABLE) == protocol['CNY_table_sha256']
    assert sha(protocol['main_protocol']) == protocol['main_protocol_sha256']
    assert protocol['removed_columns'] == REMOVED
    check_hashes(OUT, meta, 'output_sha256')
    for fold, expected in meta['checkpoint_sha256'].items():
        assert sha(OUT / '逐外年' / fold / '完成校验.json') == expected
    data, all_features, settings, _, reference = main.prepare()
    features = all_features.drop(columns=REMOVED)
    assert features.shape == (35646, 45)
    assert hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest() == protocol['features_sha256']
    target_settings = {s['target']: s for s in settings.values()}
    rows = []
    for year in range(2018, 2025):
        for target in ['CPM', 'CO3']:
            rows.append(audit_fold(data, features, target_settings[target], year, target,
                                   meta['signature'], protocol['main_protocol_signature']))
            print('CNY_NATIVE_READ_ONLY_QA_PASS', year, target, flush=True)
    for name, expected in meta['counts'].items():
        assert sum(row['verified_original_fit_counts'][name] for row in rows) == expected
    combined = table(OUT / 'OOF_春节固定选择消融_长表.csv')
    assert len(combined) == 49948
    for target in ['CPM', 'CO3']:
        part = combined[combined.target.eq(target)].reset_index(drop=True)
        pd.testing.assert_frame_equal(part[KEYS], reference[KEYS])
        assert not part.duplicated(KEYS).any()
    report = {'status': 'complete_independent_actual_model_QA',
        'timestamp': datetime.datetime.now().isoformat(), 'model_training_fits': 0,
        'frozen_outputs_modified': False, 'source_rows': 35646, 'OOF_rows_per_target': 24974,
        'design_dimensions': {'full': 45, 'trend': 17, 'residual_tree': 30},
        'audit_script_sha256': sha(__file__), 'ablation_metadata_sha256': sha(OUT / '春节固定选择消融计算元数据.json'),
        'folds': rows}
    done.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('CNY_ACTUAL_MODEL_READ_ONLY_QA_ALL_COMPLETE', flush=True)


if __name__ == '__main__':
    run()
