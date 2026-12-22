"""Strict no-history control using the original history experiment's helpers.

Seed, six candidates, common-round curves and all-six extension are unchanged;
the sole predictor difference is removing nine historical-weather columns.
"""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import test_changsha_history_features as history
from model_changsha_pm25_ozone import ROOT, SOURCE, design_matrix, load_records, write_csv
from validate_changsha_models_extended import contexts, metrics, period
import numpy as np
import pandas as pd
import xgboost as xgb

PARENT = ROOT / 'outputs/changsha_model_improvement_20261108'
HISTORY = PARENT / '历史过程参照'
OUT = PARENT / '无历史同协议参照'
KEYS = ['source_excel_row', 'Date', 'Site']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    started = perf_counter()
    rules_path = HISTORY / '历史信息实验协议.json'
    meta_path = HISTORY / '历史模型计算元数据.json'
    rules = json.loads(rules_path.read_text(encoding='utf-8'))
    old_meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if digest(history.__file__) != old_meta['script_sha256']:
        raise ValueError('History helper changed after its numerical run.')
    if int(rules['seed']) != history.SEED or rules['candidate_grid'] != {'max_depth': [2, 4, 6], 'min_child_weight': [12, 30]}:
        raise ValueError('Saved history protocol and helper constants differ.')
    if digest(SOURCE) != old_meta['source_sha256'] or xgb.__version__ != old_meta['xgboost']:
        raise ValueError('Source or XGBoost differs from the history experiment.')
    threads, workers = int(rules['nthread_per_fit']), int(rules['parallel_inner_fits'])
    data = load_records(SOURCE)
    features, specs, _ = design_matrix(data)
    history_features, history_specs, _ = history.historical_features(data)
    columns = specs['weather_o3']
    history_columns = history_specs['weather_history']
    if (len(columns), len(history_columns), len(history.WEATHER_HISTORY)) != (27, 36, 9):
        raise ValueError('Expected 27 contemporary columns plus nine historical columns.')
    if [c for c in history_columns if c not in history.WEATHER_HISTORY] != columns:
        raise ValueError('Control must equal weather_history minus its nine history columns.')
    pd.testing.assert_frame_equal(features[columns], history_features[columns], check_exact=True)
    if not np.isfinite(features[columns].to_numpy()).all():
        raise ValueError('Nonfinite no-history inputs.')
    OUT.mkdir(parents=True, exist_ok=True)
    for folder in ['.checkpoints', '模型', '逐外年']:
        (OUT / folder).mkdir(exist_ok=True)
    protocol = {
        'correction': 'Strictly matched control; earlier seed20261106 version archived separately.',
        'source_sha256': digest(SOURCE), 'historical_protocol_sha256': digest(rules_path),
        'historical_helper_script_sha256': digest(history.__file__),
        'seed': history.SEED, 'nthread_per_fit': threads, 'parallel_inner_fits': workers,
        'candidate_grid': rules['candidate_grid'], 'fixed_parameters': rules['fixed_parameters'],
        'outer_research_years': history.YEARS, 'inner_validation_years': rules['inner_validation_years'],
        'round_selection': rules['round_selection'], 'initial_round_budget': rules['initial_round_budget'],
        'extension_trigger': rules['extension_trigger'], 'extended_round_budget': rules['extended_round_budget'],
        'extension': rules['extension'], 'no_outer_selection': True,
        'weather_history_columns': history_columns, 'no_history_columns': columns,
        'only_removed_columns': history.WEATHER_HISTORY,
        'raw_prediction_unclipped': True, 'Kmeans_as_predictor': False,
    }
    history.write_json(OUT / '同协议无历史运行协议.json', protocol)
    feature_hash = hashlib.sha256(pd.util.hash_pandas_object(features[columns], index=True).to_numpy().tobytes()).hexdigest()
    signature = hashlib.sha256(json.dumps({'protocol': protocol, 'feature_hash': feature_hash,
                                          'xgboost': xgb.__version__}, sort_keys=True).encode()).hexdigest()
    base = {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
            'nthread': threads, 'seed': history.SEED, **rules['fixed_parameters'], 'device': 'cpu'}
    reference = pd.read_csv(HISTORY / '历史模型年度OOF逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    predictions, selections, curves, candidates = [], [], [], []
    for year in history.YEARS:
        fold_started = perf_counter()
        print('MATCHED_NO_HISTORY_START', year, 'seed', history.SEED, flush=True)
        chosen, params, curve, summary = history.choose_inside_fold(
            data, features, columns, 'expanding_no_history', year, base,
            OUT / '.checkpoints', signature, workers)
        start, stop = period(year)
        train, test = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
        training = xgb.DMatrix(features.loc[train, columns], label=data.loc[train, 'CPM'], nthread=threads)
        model = xgb.train(params, training, num_boost_round=int(chosen['rounds']))
        fitted = model.predict(xgb.DMatrix(features.loc[test, columns], nthread=threads))
        if not np.isfinite(fitted).all():
            raise ValueError('Nonfinite outer predictions.')
        model_path = OUT / '模型' / f'expanding_no_history_{year}.ubj'
        model.save_model(model_path)
        part = data.loc[test, [*KEYS, 'CPM', 'CO3', 'custom_year', 'get_season', 'Regime_code', 'Kmeans_cluster']].copy()
        part['outer_year'] = year
        part['pred_expanding_no_history'] = fitted
        fold_reference = reference.loc[reference.outer_year.eq(year), KEYS].reset_index(drop=True)
        pd.testing.assert_frame_equal(part[KEYS].reset_index(drop=True), fold_reference)
        write_csv(part, OUT / '逐外年' / f'{year}_OOF预测.csv')
        selections.append({**chosen, 'feature_count': len(columns), **params,
                           'model_sha256': digest(model_path), 'n_train': int(train.sum()),
                           'n_test': int(test.sum()), 'nonpositive_count': int(np.sum(fitted <= 0))})
        predictions.append(part)
        curves.append(curve)
        candidates.extend(summary)
        write_csv(pd.DataFrame(selections), OUT / '各折参数与公共轮数.csv')
        write_csv(pd.DataFrame(candidates), OUT / '候选选择完整记录.csv')
        print('MATCHED_NO_HISTORY_FINISHED', year, 'rounds', chosen['rounds'],
              metrics(data.loc[test, 'CPM'].to_numpy(), fitted),
              f'seconds={perf_counter()-fold_started:.1f}', flush=True)
    result = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(result[KEYS], reference[KEYS])
    if len(result) != 24974 or not result.source_excel_row.is_unique:
        raise ValueError('Expected all 24,974 original OOF rows.')
    trace = pd.concat(curves, ignore_index=True)
    fit_rows = trace[['outer_year', 'information_set', 'candidate', 'inner_validation_year', 'round_budget']].drop_duplicates()
    score_rows = []
    for identity, part in contexts(result, include_sites=True):
        score_rows.append({**identity, 'model': 'expanding_no_history', 'n_records': len(part),
                           'n_dates': part.Date.nunique(), 'n_sites': part.Site.nunique(),
                           'nonpositive_count': int(part.pred_expanding_no_history.le(0).sum()),
                           **metrics(part.CPM.to_numpy(), part.pred_expanding_no_history.to_numpy())})
    tables = {'无历史同协议OOF预测.csv': result, '完整内层学习曲线.csv': trace,
              '年度季节气象类与站点指标.csv': pd.DataFrame(score_rows)}
    for name, frame in tables.items():
        write_csv(frame, OUT / name)
    metadata = {
        'selection': 'Exact history helper, seed, six candidates, common curves and all-six extension; only remove nine historical-weather columns.',
        'outer_labels_used_for_selection': False, 'source_sha256': digest(SOURCE),
        'script_sha256': digest(__file__), 'historical_helper_sha256': digest(history.__file__),
        'historical_protocol_sha256': digest(rules_path), 'protocol_sha256': digest(OUT / '同协议无历史运行协议.json'),
        'seed': history.SEED, 'fixed_parameters': base, 'features': columns,
        'initial_inner_tree_fits': 84, 'actual_inner_tree_fits': len(fit_rows),
        'extended_inner_tree_fits': len(fit_rows) - 84, 'outer_tree_fits': 7,
        'total_new_tree_fits': len(fit_rows) + 7, 'records': len(result),
        'models_saved': 7, 'raw_prediction_clipped': False,
        'legacy_backup_directory': str(PARENT / '无历史旧参照_种子不同'),
        'pipeline_summaries': selections, 'feature_matrix_sha256': feature_hash,
        'elapsed_seconds': perf_counter() - started, 'xgboost': xgb.__version__,
        'output_sha256': {name: digest(OUT / name) for name in [*tables, '各折参数与公共轮数.csv', '候选选择完整记录.csv']},
    }
    history.write_json(OUT / '同协议无历史参照元数据.json', metadata)
    print('MATCHED_NO_HISTORY_COMPLETE', 'inner_fits', len(fit_rows), 'outer_fits', 7,
          'SHA', digest(OUT / '无历史同协议OOF预测.csv'), f'seconds={perf_counter()-started:.1f}', flush=True)
    return result


if __name__ == '__main__':
    run()
