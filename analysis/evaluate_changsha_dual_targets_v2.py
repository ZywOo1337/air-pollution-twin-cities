"""Independent, frozen evaluation of the six nested dual-target specifications.

Read-only for source/training artifacts. This script never fits a model, chooses
an outer-score winner, or grants the final observational-screening gate.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for option in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(option, '1')

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, load_records, design_matrix
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

BASE = ROOT / 'outputs/changsha_stage2_stage3_20261111'
TRAIN = BASE / '双目标验证'
OUT = BASE / '第二步验收'
KEYS = ['source_excel_row', 'Site', 'Date']
YEARS = list(range(2018, 2025))
TARGETS = ['CPM', 'CO3']
SPECS = ['weather', 'weather_history', 'conditional_current']
MODELS = ['XGB', 'Ridge', 'season_median', 'site_season_median']
SEED = 20261111
REPEATS = 2000
TOL = .003


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(type(value).__name__)


def save_json(value, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native), encoding='utf-8')
    temp.replace(path)


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def period(year):
    return pd.Timestamp(year, 3, 1), pd.Timestamp(year + 1, 3, 1)


def assert_keys(actual, expected):
    if actual.duplicated(KEYS).any() or actual.source_excel_row.duplicated().any():
        raise AssertionError('Duplicate row key.')
    pd.testing.assert_frame_equal(actual[KEYS].reset_index(drop=True),
                                  expected[KEYS].reset_index(drop=True), check_dtype=False)


def frozen_protocol(train):
    main = read_json(train / '运行协议.json')
    return {
        'version': 'independent-dual-evaluation-20261111-v1',
        'evaluator_sha256': sha(__file__), 'training_protocol_sha256': sha(train / '运行协议.json'),
        'training_signature': main['signature'], 'source_sha256': sha(SOURCE),
        'descriptors_sha256': sha(train / '输出schema与模型描述.json'),
        'targets': TARGETS, 'specifications': SPECS, 'outer_years': YEARS,
        'expected_source_records': 35646, 'expected_OOF_keys_per_configuration': 24974,
        'expected_completed_models': 42, 'expected_long_predictions': 149844,
        'score_models': MODELS, 'raw_predictions': 'retain negative/zero; no clipping',
        'contexts': ['pooled', 'annual', 'season', 'Regime_code', 'Site'],
        'score_subsets': ['all', 'training_P75', 'training_P90'],
        'high_value_rule': 'target >= linear quantile of all source rows strictly before outer March 1',
        'metrics': ['RMSE', 'MAE', 'R2', 'bias_prediction_minus_observed'],
        'comparisons': 'XGB vs same-spec Ridge and training Site-season median; both XGB and Ridge weather-history/conditional vs own weather',
        'bootstrap': {
            'seed': SEED, 'repeats': REPEATS, 'primary_days': 14, 'sensitivity_days': [7, 28],
            'primary_contexts': ['pooled', 'annual'], 'sensitivity_contexts': ['pooled'],
            'P90_contexts': ['pooled'], 'metrics': ['RMSE', 'MAE'],
            'block_definition': 'non-overlapping calendar blocks anchored March/June/September/December 1 within each research-year x season; final partial block retained',
            'resampling': 'same number of observed calendar blocks drawn with replacement independently in each research-year x season; all sites on the same date stay together',
            'empty_tail_blocks': 'keep every all-record block and set P90 loss/count to zero if no P90 record; never rebuild blocks from tail-only rows',
            'conditioning': 'fixed nested OOF predictions and fixed observed-tail mask; not model-refit uncertainty',
            'CI': 'unadjusted percentile 2.5/97.5%; supported if >=5 positive-loss blocks, >=30 selected dates and >=95% finite draws',
        },
        'audit': ['all 42 completion hashes', 'source+script+helper fingerprints',
                  'all keys and labels', 'calendar-history independent reconstruction',
                  'chronology', 'complete curves and independent inner winner',
                  'XGB/Ridge replay all OOF rows', 'training-only medians',
                  'grouped native exact SHAP all OOF rows',
                  'conditional full exact interaction matrices all OOF rows'],
        'native_nthread': 1, 'batch_rows': 1024, 'SHAP_absolute_tolerance': TOL,
        'gate_policy': 'write proposed_gate only, never final allow=true; root separately integrates support/ALE and makes final acceptance',
        'not_new_blind_test': True, 'units_and_Day_aggregation_unverified': True,
        'causal_or_WRF_claims_not_accepted_by_prediction_scores': True,
    }


def ensure_protocol(train, out, protocol_only=False):
    out.mkdir(parents=True, exist_ok=True)
    p = out / '评价预定义协议.json'
    current = frozen_protocol(train)
    if p.exists():
        if read_json(p) != current:
            raise ValueError('Evaluator/source/training protocol changed after evaluation freeze.')
    elif protocol_only:
        save_json(current, p)
    else:
        raise ValueError('Run --protocol-only before any evaluation.')
    return current


def prepare_independent(main):
    if sha(SOURCE) != main['source_sha256']:
        raise AssertionError('Source hash differs from frozen training protocol.')
    if sha(ROOT / 'analysis/train_changsha_dual_targets_v2.py') != main['script_sha256_at_start']:
        raise AssertionError('Training script changed.')
    for name, expected in main['helper_script_sha256'].items():
        if sha(ROOT / 'analysis' / name) != expected:
            raise AssertionError('Training helper changed: ' + name)
    signature_body = {k: v for k, v in main.items() if k != 'signature'}
    signature = hashlib.sha256(json.dumps(signature_body, sort_keys=True, ensure_ascii=False,
                                         default=native).encode()).hexdigest()
    if signature != main['signature']:
        raise AssertionError('Training protocol self-signature invalid.')
    data = load_records(SOURCE)
    if not data.source_excel_row.is_unique:
        raise AssertionError('Source row id not unique.')
    base, _, _ = design_matrix(data)
    features = base.copy()
    history_audit = []
    # Independently construct real-calendar history, without calling the trainer's helper.
    for site, part in data.groupby('Site', sort=True):
        calendar = pd.date_range(part.Date.min(), part.Date.max(), freq='D')
        raw = part.set_index('Date').reindex(calendar)
        for field in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Day_TP']:
            prior = raw[field].shift(1)
            if field == 'Day_TP':
                mapping = {'hist_Day_TP_sum_prev3': prior.rolling(3, min_periods=3).sum()}
            else:
                mapping = {'hist_' + field + '_lag1': prior,
                           'hist_' + field + '_mean_prev3': prior.rolling(3, min_periods=3).mean()}
            for name, values in mapping.items():
                features.loc[part.index, name] = values.reindex(part.Date).to_numpy()
                history_audit.append({'Site': site, 'feature': name, 'n_source_rows': len(part),
                                      'n_missing': int(values.reindex(part.Date).isna().sum()),
                                      'earliest_possible_source_offset_days': -3 if 'prev3' in name else -1,
                                      'latest_possible_source_offset_days': -1})
    features['CPM'] = data.CPM
    features['CO3'] = data.CO3
    features = features.astype(np.float32)
    weather = main['configurations']['CPM__weather']['features']
    past = [c for c in main['configurations']['CPM__weather_history']['features'] if c not in weather]
    features = features[[*weather, *past, 'CPM', 'CO3']]
    feature_hash = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest()
    if feature_hash != main['feature_matrix_sha256']:
        raise AssertionError('Independently rebuilt full feature matrix fingerprint differs.')
    ref = data[data.custom_year.between(2018, 2024)].reset_index(drop=True)
    if len(ref) != 24974 or ref.Site.nunique() != 10:
        raise AssertionError('Fixed outer reference differs.')
    historical = pd.read_csv(TRAIN / '过去天气_日期与源行审计.csv')
    if len(historical) != 35646:
        raise AssertionError('History source audit incomplete.')
    return data, features, ref, pd.DataFrame(history_audit)


def check_inner(folder, info, data):
    year = int(info['year'])
    splits = pd.read_csv(folder / '内层训练验证日期.csv')
    if splits.inner_year.tolist() != [year - 2, year - 1]:
        raise AssertionError('Inner years differ.')
    for row in splits.itertuples(index=False):
        start, stop = period(row.inner_year)
        train, valid = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
        for key, value in [('n_train', int(train.sum())), ('n_valid', int(valid.sum()))]:
            if getattr(row, key) != value:
                raise AssertionError('Inner record counts differ.')
        for key, value in [('train_first', data.loc[train, 'Date'].min()),
                           ('train_last', data.loc[train, 'Date'].max()),
                           ('valid_first', data.loc[valid, 'Date'].min()),
                           ('valid_last', data.loc[valid, 'Date'].max())]:
            if pd.Timestamp(getattr(row, key)) != value:
                raise AssertionError('Inner chronology differs.')
        if not data.loc[train, 'Date'].max() < start < period(year)[0]:
            raise AssertionError('Inner/outer temporal overlap.')
    curves = pd.read_csv(folder / 'XGB_完整内层学习曲线.csv.gz')
    summary = pd.read_csv(folder / 'XGB_全部候选摘要.csv')
    np.testing.assert_allclose(curves.mean_RMSE, (curves.inner1_RMSE + curves.inner2_RMSE) / 2,
                               rtol=0, atol=2e-9)
    if set(curves.budget.unique()) not in [{1000}, {1000, 2000}]:
        raise AssertionError('Unexpected training budget.')
    stage_winners = []
    for budget, stage in curves.groupby('budget', sort=True):
        if set(stage.candidate) != set(range(1, 7)):
            raise AssertionError('Not every candidate received a common budget.')
        selected_rows = []
        for candidate, part in stage.groupby('candidate', sort=True):
            if part['round'].tolist() != list(range(1, int(budget) + 1)):
                raise AssertionError('Incomplete learning curve.')
            best = part.iloc[int(np.argmin(part.mean_RMSE.to_numpy()))]
            selected_rows.append(best)
            saved = summary[summary.budget.eq(budget) & summary.candidate.eq(candidate)].iloc[0]
            if int(saved.rounds) != int(best['round']):
                raise AssertionError('Candidate round selected incorrectly.')
            np.testing.assert_allclose(saved.mean_inner_RMSE, best.mean_RMSE, rtol=0, atol=1e-7)
        winner = min(selected_rows, key=lambda r: (r.mean_RMSE, r.candidate))
        stage_winners.append(winner)
        selected_saved = summary[summary.budget.eq(budget) & summary.stage_winner]
        if len(selected_saved) != 1 or int(selected_saved.iloc[0].candidate) != int(winner.candidate):
            raise AssertionError('Wrong stage winner.')
    should_extend = int(stage_winners[0]['round']) >= 950
    if should_extend != (len(stage_winners) == 2):
        raise AssertionError('Prespecified full-grid extension not followed.')
    final = stage_winners[-1]
    chosen = info['xgb_selection']
    if (int(chosen['candidate']), int(chosen['rounds']), int(chosen['budget'])) != (
            int(final.candidate), int(final['round']), int(final.budget)):
        raise AssertionError('Saved model not inner-selected winner.')
    depth, child = list(__import__('itertools').product([2, 4, 6], [12, 30]))[int(final.candidate) - 1]
    if (chosen['depth'], chosen['child']) != (depth, child):
        raise AssertionError('Selected grid parameters differ from selected candidate.')
    expected_parameters = {'objective': 'reg:squarederror', 'eval_metric': 'rmse', 'tree_method': 'hist',
                           'device': 'cpu', 'nthread': 4, 'seed': SEED, 'eta': .05, 'lambda': 5.,
                           'max_bin': 256, 'subsample': .85, 'colsample_bytree': .9,
                           'max_depth': depth, 'min_child_weight': child}
    if info['xgb_parameters'] != expected_parameters:
        raise AssertionError('Saved training parameters differ from frozen finite grid.')
    if bool(chosen['round_budget_unresolved']) != (chosen['rounds'] >= chosen['budget'] - 50):
        raise AssertionError('Round-boundary flag differs.')
    ridge = pd.read_csv(folder / 'Ridge_全部内层候选.csv')
    if ridge.alpha.tolist() != [.1, 1., 10., 100., 1000.]:
        raise AssertionError('Ridge candidate grid differs.')
    np.testing.assert_allclose(ridge.mean_inner_RMSE, (ridge.inner1_RMSE + ridge.inner2_RMSE) / 2,
                               rtol=0, atol=1e-7)
    winner = ridge.sort_values(['mean_inner_RMSE', 'candidate_order'], kind='stable').iloc[0]
    if info['ridge_selection']['alpha'] != winner.alpha or int(ridge.selected.sum()) != 1:
        raise AssertionError('Ridge chosen outside independent inner comparison.')
    return {'n_inner_XGB_fits': int(12 * len(stage_winners)), 'n_inner_Ridge_fits': 10,
            'curve_rows': len(curves), 'round_budget_unresolved': chosen['round_budget_unresolved']}


def absmax(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def audit_descriptor(desc, main, data, features, threads=1):
    folder = Path(desc['checkpoint_path']).parent
    checkpoint = read_json(desc['checkpoint_path'])
    if checkpoint['signature'] != main['signature']:
        raise AssertionError('Checkpoint protocol mismatch.')
    for name, expected in checkpoint['artifact_sha256'].items():
        if sha(folder / name) != expected:
            raise AssertionError('Checkpoint artifact changed: ' + str(folder / name))
    info = read_json(desc['metadata_path'])
    target, spec, year = desc['target'], desc['spec'], int(desc['outer_year'])
    setting = main['configurations'][target + '__' + spec]
    columns, groups = setting['features'], setting['groups']
    if info['features'] != columns or desc['columns'] != columns or info['groups'] != groups:
        raise AssertionError('Feature order/groups changed.')
    flat = [c for members in groups.values() for c in members]
    if sorted(flat) != sorted(columns) or len(flat) != len(set(flat)):
        raise AssertionError('Feature grouping is incomplete or duplicated.')
    if len(columns) != {'weather': 26, 'weather_history': 35, 'conditional_current': 27}[spec]:
        raise AssertionError('Wrong input dimension.')
    if target in columns or any(c in columns for c in ['CCO', 'CNO2', 'CSO2']):
        raise AssertionError('Target/unplanned gas leakage.')
    other = 'CO3' if target == 'CPM' else 'CPM'
    if (other in columns) != (spec == 'conditional_current'):
        raise AssertionError('Conditional pollutant information boundary differs.')
    if spec != 'weather_history' and any(c.startswith('hist_') for c in columns):
        raise AssertionError('History leakage into instantaneous specification.')
    if any(c.startswith('hist_') and ('CPM' in c or 'CO3' in c) for c in columns):
        raise AssertionError('Pollution memory in weather-only model.')
    start, stop = period(year)
    train, test = data.Date.lt(start), data.Date.ge(start) & data.Date.lt(stop)
    if info['n_train'] != int(train.sum()) or info['n_test'] != int(test.sum()):
        raise AssertionError('Outer count mismatch.')
    for key, expected in [('train_first', data.loc[train, 'Date'].min()),
                          ('train_last', data.loc[train, 'Date'].max()),
                          ('test_first', data.loc[test, 'Date'].min()),
                          ('test_last', data.loc[test, 'Date'].max())]:
        if pd.Timestamp(info[key]) != expected:
            raise AssertionError('Outer chronology differs.')
    inner = check_inner(folder, info, data)
    part = pd.read_csv(desc['prediction_path'], parse_dates=['Date'], float_precision='round_trip')
    source = data.loc[test].reset_index(drop=True)
    assert_keys(part, source)
    if not part.target.eq(target).all() or not part.spec.eq(spec).all() or not part.outer_year.eq(year).all():
        raise AssertionError('Prediction model identity mismatch.')
    np.testing.assert_array_equal(part.target_value, source[target])
    for c in ['CPM', 'CO3', 'custom_year', 'Regime_code', 'get_season', 'Kmeans_cluster']:
        np.testing.assert_array_equal(part[c], source[c])
    if not np.isfinite(part[['target_value', *['pred_' + m for m in MODELS]]].to_numpy()).all():
        raise AssertionError('Incomplete predictions.')
    model = xgb.Booster(params={'nthread': threads})
    model.load_model(desc['model_path'])
    model.set_param({'nthread': threads})
    if model.feature_names != columns or model.num_boosted_rounds() != info['xgb_selection']['rounds']:
        raise AssertionError('Saved XGB features/rounds mismatch.')
    dm = xgb.DMatrix(features.loc[test, columns], nthread=threads)
    xpred = model.predict(dm)
    xerr = absmax(xpred, part.pred_XGB)
    ridge = joblib.load(desc['ridge_model_path'])
    if ridge['feature_names'] != columns or ridge['target'] != target or ridge['spec'] != spec:
        raise AssertionError('Ridge artifact identity mismatch.')
    pipeline = ridge['pipeline']
    rpred = pipeline.predict(features.loc[test, columns])
    rerr = absmax(rpred, part.pred_Ridge)
    if max(xerr, rerr) > 1e-6:
        raise AssertionError('Model replay prediction changed.')
    # The fitted SimpleImputer receives float32; its even-count median is
    # rounded in that input precision. Reproduce it before comparing values.
    train_array = features.loc[train, columns].to_numpy()
    med = np.nanmedian(train_array, axis=0)
    np.testing.assert_allclose(pipeline.named_steps['imputer'].statistics_, med, rtol=0, atol=1e-6)
    transformed = pipeline.named_steps['imputer'].transform(features.loc[train, columns])
    np.testing.assert_allclose(pipeline.named_steps['scaler'].mean_, transformed.mean(axis=0, dtype=float), rtol=0, atol=1e-7)
    if pipeline.named_steps['ridge'].alpha != info['ridge_selection']['alpha']:
        raise AssertionError('Saved Ridge alpha differs.')
    history = data.loc[train]
    seasonal = source.get_season.map(history.groupby('get_season')[target].median())
    local = history.groupby(['Site', 'get_season'])[target].median().reindex(
        pd.MultiIndex.from_frame(source[['Site', 'get_season']])).to_numpy()
    local = np.where(np.isfinite(local), local, seasonal.to_numpy())
    if max(absmax(seasonal, part.pred_season_median), absmax(local, part.pred_site_season_median)) > 1e-7:
        raise AssertionError('Training-only median baseline differs.')
    shp = pd.read_csv(desc['SHAP_path'], parse_dates=['Date'], float_precision='round_trip')
    assert_keys(shp, source)
    groups_error = absmax(shp[list(groups)].sum(axis=1) + shp.SHAP_bias, xpred)
    shap_native_error, pair_error, symmetry, row_error, total_error = 0., 0., 0., 0., 0.
    tensor_shape = None
    interaction = None
    if spec == 'conditional_current':
        interaction = pd.read_csv(desc['conditional_interaction_path'], parse_dates=['Date'], float_precision='round_trip')
        assert_keys(interaction, source)
        if not interaction.other_pollutant_column.eq(other).all():
            raise AssertionError('Wrong conditional interaction pollutant.')
        np.testing.assert_array_equal(interaction[other], source[other])
    positions = {g: [columns.index(c) for c in members] for g, members in groups.items()}
    xpart = features.loc[test, columns].reset_index(drop=True)
    for first in range(0, len(xpart), 1024):
        last = min(first + 1024, len(xpart))
        matrix = xgb.DMatrix(xpart.iloc[first:last], nthread=threads)
        contrib = model.predict(matrix, pred_contribs=True, approx_contribs=False, strict_shape=True)[:, 0]
        ordinary = np.column_stack([contrib[:, ix].astype(float).sum(axis=1) for ix in positions.values()])
        shap_native_error = max(shap_native_error, absmax(ordinary, shp.iloc[first:last][list(groups)]),
                                absmax(contrib[:, -1], shp.iloc[first:last].SHAP_bias))
        if interaction is not None:
            tensor = model.predict(matrix, pred_interactions=True, approx_contribs=False, strict_shape=True)
            if tensor.shape != (last - first, 1, len(columns) + 1, len(columns) + 1):
                raise AssertionError('Wrong native exact interaction shape.')
            tensor_shape = [None, 1, len(columns) + 1, len(columns) + 1]
            tensor = tensor[:, 0]
            rh, oi = columns.index('Day_RH'), columns.index(other)
            saved = interaction.iloc[first:last]
            pair_error = max(pair_error, absmax(saved.Phi_RH_other, tensor[:, rh, oi]),
                             absmax(saved.Phi_other_RH, tensor[:, oi, rh]),
                             absmax(saved.pair2Phi_RH_other, tensor[:, rh, oi] + tensor[:, oi, rh]))
            for label, pos in [('RH', rh), ('other', oi), ('ws10', columns.index('ws10')),
                               ('BLH', columns.index('Day_BLH'))]:
                pair_error = max(pair_error, absmax(saved['ordinary_' + label], contrib[:, pos]),
                                 absmax(saved['main_' + label], tensor[:, pos, pos]))
            symmetry = max(symmetry, absmax(tensor, tensor.swapaxes(1, 2)))
            row_error = max(row_error, absmax(tensor.sum(axis=2, dtype=float), contrib))
            total_error = max(total_error, absmax(tensor.sum(axis=(1, 2), dtype=float), xpred[first:last]))
    if max(groups_error, shap_native_error, pair_error, symmetry, row_error, total_error) > TOL:
        raise AssertionError('SHAP exact/additivity QA failed.')
    evidence = {'outer_year': year, 'target': target, 'spec': spec, 'status': 'PASS',
                'n_train': int(train.sum()), 'n_test': len(part), 'n_test_dates': part.Date.nunique(),
                'n_features': len(columns), 'n_groups': len(groups),
                'XGB_replay_max_abs': xerr, 'Ridge_replay_max_abs': rerr,
                'SHAP_grouped_additivity_max_abs': groups_error, 'SHAP_native_replay_max_abs': shap_native_error,
                'conditional_saved_pair_and_main_max_abs': pair_error,
                'conditional_full_matrix_symmetry_max_abs': symmetry,
                'conditional_full_matrix_row_sum_max_abs': row_error,
                'conditional_full_matrix_prediction_max_abs': total_error,
                'conditional_native_shape': tensor_shape, 'artifact_count': len(checkpoint['artifact_sha256']),
                'checkpoint_sha256': sha(desc['checkpoint_path']), **inner,
                'artifact_sha256': checkpoint['artifact_sha256']}
    print('INDEPENDENT_AUDIT_PASS', year, target, spec, 'rows', len(part), flush=True)
    return part, evidence


def metric_values(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if not len(y):
        return {k: np.nan for k in ['RMSE', 'MAE', 'R2', 'bias']}
    residual = p - y
    denominator = np.sum((y - y.mean()) ** 2)
    return {'RMSE': float(np.sqrt(np.mean(residual ** 2))),
            'MAE': float(np.mean(np.abs(residual))),
            'R2': float(1 - np.sum(residual ** 2) / denominator) if denominator > 0 else np.nan,
            'bias': float(residual.mean())}


def contexts(frame):
    yield 'pooled', 'ALL', frame
    for scope, field in [('annual', 'outer_year'), ('season', 'get_season'),
                         ('Regime_code', 'Regime_code'), ('Site', 'Site')]:
        for name, part in frame.groupby(field, sort=True):
            yield scope, name, part


def thresholds(data):
    return pd.DataFrame([{'outer_year': year, 'target': target,
                          'train_n': int(data.Date.lt(period(year)[0]).sum()),
                          'train_last': data.loc[data.Date.lt(period(year)[0]), 'Date'].max(),
                          'training_P75': data.loc[data.Date.lt(period(year)[0]), target].quantile(.75),
                          'training_P90': data.loc[data.Date.lt(period(year)[0]), target].quantile(.90)}
                         for target in TARGETS for year in YEARS])


def scores_for(part, cuts):
    target, spec = part.target.iloc[0], part.spec.iloc[0]
    part = part.merge(cuts[cuts.target.eq(target)].drop(columns='target'), on='outer_year', validate='many_to_one')
    rows = []
    for scope, name, context in contexts(part):
        for subset in ['all', 'training_P75', 'training_P90']:
            selected = context if subset == 'all' else context[context.target_value.ge(context[subset])]
            for model in MODELS:
                rows.append({'target': target, 'spec': spec, 'model': model, 'scope': scope,
                             'context': name, 'subset': subset, 'n_records': len(selected),
                             'n_dates': selected.Date.nunique(), 'n_sites': selected.Site.nunique(),
                             'nonpositive_predictions': int(selected['pred_' + model].le(0).sum()),
                             **metric_values(selected.target_value, selected['pred_' + model])})
    return rows


def paired_catalog():
    rows = []
    for spec in SPECS:
        for baseline in ['Ridge', 'site_season_median']:
            rows.append({'comparison': spec + '__XGB_vs_' + baseline,
                         'baseline': spec + '__' + baseline, 'comparison_model': spec + '__XGB',
                         'information': 'same information; separate inner model selection' if baseline == 'Ridge'
                         else 'training Site-season reference; richer weather covariates in XGB'})
    for spec in ['weather_history', 'conditional_current']:
        for model in ['XGB', 'Ridge']:
            rows.append({'comparison': spec + '_vs_weather__' + model,
                         'baseline': 'weather__' + model, 'comparison_model': spec + '__' + model,
                         'information': 'past observed weather added' if spec == 'weather_history'
                         else 'other current pollutant added; conditional prediction only'})
    return pd.DataFrame(rows)


def loss_blocks(frame, columns, days, selection=None):
    month = frame.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    if month.isna().any() or not frame.outer_year.eq(frame.custom_year).all():
        raise AssertionError('Research year/season block identity mismatch.')
    anchor = pd.to_datetime({'year': frame.custom_year, 'month': month, 'day': 1})
    loss = frame[['outer_year', 'get_season', 'Date', 'Site']].copy()
    loss['calendar_block'] = ((frame.Date - anchor).dt.days // days).astype(int)
    chosen = np.ones(len(frame), dtype=bool) if selection is None else np.asarray(selection, dtype=bool)
    if chosen.shape != (len(frame),):
        raise AssertionError('Tail mask not aligned.')
    loss['n_records'] = chosen.astype(int)
    fields = ['n_records']
    for model, column in columns.items():
        residual = frame[column].to_numpy(dtype=float) - frame.target_value.to_numpy(dtype=float)
        loss[model + '__absolute'] = np.where(chosen, np.abs(residual), 0.)
        loss[model + '__square'] = np.where(chosen, residual ** 2, 0.)
        fields.extend([model + '__absolute', model + '__square'])
    group = ['outer_year', 'get_season', 'calendar_block']
    result = loss.groupby(group, sort=True)[fields].sum()
    audit = loss.groupby(group, sort=True).agg(n_dates=('Date', 'nunique'), first_date=('Date', 'min'),
                                               last_date=('Date', 'max'))
    selected_dates = loss[chosen].groupby(group, sort=True).Date.nunique()
    result = result.join(audit)
    result['n_selected_dates'] = selected_dates.reindex(result.index).fillna(0).astype(int)
    return result.reset_index(), fields


def paired_ci(frame, columns, catalog, days, annual, subset):
    selection = None if subset == 'all' else frame.target_value.ge(frame.training_P90).to_numpy()
    blocks, fields = loss_blocks(frame, columns, days, selection)
    parts = [('pooled', 'ALL', blocks)]
    if annual:
        parts += [('annual', int(year), group) for year, group in blocks.groupby('outer_year', sort=True)]
    rng = np.random.default_rng(SEED + days)
    rows, manifests = [], []
    for scope, context, part in parts:
        actual = part[fields].sum().to_numpy(dtype=float)
        draws = np.zeros((REPEATS, len(fields)), dtype=float)
        draw_hash = hashlib.sha256()
        for _, stratum in part.groupby(['outer_year', 'get_season'], sort=True):
            values = stratum[fields].to_numpy(dtype=float)
            selections = rng.integers(0, len(values), size=(REPEATS, len(values)))
            draw_hash.update(selections.tobytes())
            draws += values[selections].sum(axis=1)
        dates = int(part.n_selected_dates.sum())
        positive = int(part.n_records.gt(0).sum())
        manifests.append({'target': frame.target.iloc[0], 'scope': scope, 'context': context,
                          'subset': subset, 'block_days': days, 'draw_indices_sha256': draw_hash.hexdigest(),
                          'n_blocks': len(part), 'n_positive_blocks': positive})
        for pair in catalog.itertuples(index=False):
            for metric, suffix in [('RMSE', '__square'), ('MAE', '__absolute')]:
                basepos, newpos = fields.index(pair.baseline + suffix), fields.index(pair.comparison_model + suffix)
                b = actual[basepos] / actual[0] if actual[0] > 0 else np.nan
                n = actual[newpos] / actual[0] if actual[0] > 0 else np.nan
                bd = np.divide(draws[:, basepos], draws[:, 0], out=np.full(REPEATS, np.nan), where=draws[:, 0] > 0)
                nd = np.divide(draws[:, newpos], draws[:, 0], out=np.full(REPEATS, np.nan), where=draws[:, 0] > 0)
                if metric == 'RMSE':
                    b, n, bd, nd = np.sqrt(b), np.sqrt(n), np.sqrt(bd), np.sqrt(nd)
                gains = bd - nd
                valid = gains[np.isfinite(gains)]
                supported = positive >= 5 and dates >= 30 and len(valid) >= .95 * REPEATS
                lo, hi = np.quantile(valid, [.025, .975]) if supported else (np.nan, np.nan)
                rows.append({'target': frame.target.iloc[0], 'scope': scope, 'context': context,
                             'subset': subset, 'comparison': pair.comparison, 'baseline_model': pair.baseline,
                             'comparison_model': pair.comparison_model, 'information': pair.information,
                             'metric': metric, 'block_days': days, 'repeats': REPEATS,
                             'n_records': int(actual[0]), 'n_dates': dates, 'n_blocks': len(part),
                             'n_positive_blocks': positive, 'n_zero_count_draws': int(np.sum(draws[:, 0] == 0)),
                             'valid_draws': len(valid), 'CI_supported': supported,
                             'baseline': b, 'comparison_value': n, 'gain_baseline_minus_comparison': b - n,
                             'gain_lo95': lo, 'gain_hi95': hi,
                             'conditional_on_fixed_predictions': True})
    blocks['target'] = frame.target.iloc[0]
    blocks['subset'] = subset
    blocks['block_days'] = days
    return pd.DataFrame(rows), blocks, manifests


def run(train=TRAIN, out=OUT, protocol_only=False, partial_audit=False):
    started = perf_counter()
    train, out = Path(train), Path(out)
    evaluation_protocol = ensure_protocol(train, out, protocol_only)
    if protocol_only:
        print('EVALUATION_PROTOCOL_FROZEN', out / '评价预定义协议.json', flush=True)
        return
    main = read_json(train / '运行协议.json')
    schema = read_json(train / '输出schema与模型描述.json')
    descriptors = schema['descriptors']
    if len(descriptors) != 42 or schema['protocol_signature'] != main['signature']:
        raise AssertionError('Expected frozen 42 descriptors.')
    complete = [d for d in descriptors if Path(d['checkpoint_path']).exists()]
    if not partial_audit and len(complete) != 42:
        raise ValueError(f'Only {len(complete)}/42 checkpoints complete; no final evaluation yet.')
    data, features, ref, history_audit = prepare_independent(main)
    audits, parts = [], []
    for desc in complete:
        part, evidence = audit_descriptor(desc, main, data, features)
        parts.append(part)
        audits.append(evidence)
    status = {'completed_descriptors': len(complete), 'planned_descriptors': 42,
              'all_audited_completed_PASS': True, 'partial_audit': partial_audit,
              'source_sha256': sha(SOURCE), 'training_protocol_sha256': sha(train / '运行协议.json'),
              'evaluation_protocol_sha256': sha(out / '评价预定义协议.json'), 'models': audits,
              'elapsed_seconds': perf_counter() - started}
    if partial_audit:
        save_json(status, out / '进行中已完成模型独立审核.json')
        print('PARTIAL_AUDIT_COMPLETE', len(audits), flush=True)
        return
    if (out / '独立评价计算元数据.json').exists():
        raise ValueError('Evaluation already complete; preserve frozen evidence.')
    cuts = thresholds(data)
    pooled = pd.concat(parts, ignore_index=True)
    if len(pooled) != 149844:
        raise AssertionError('Incomplete long predictions.')
    scores, by_config = [], {}
    for (target, spec), part in pooled.groupby(['target', 'spec'], sort=False):
        part = part.sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
        assert_keys(part, ref)
        by_config[(target, spec)] = part
        scores.extend(scores_for(part, cuts))
    comparisons = paired_catalog()
    ci_tables, block_tables, manifests = [], [], []
    for target in TARGETS:
        joint = by_config[(target, 'weather')][[*KEYS, 'outer_year', 'custom_year', 'get_season', 'target', 'target_value']].copy()
        columns = {}
        for spec in SPECS:
            part = by_config[(target, spec)]
            for model in MODELS:
                name = spec + '__' + model
                joint[name] = part['pred_' + model].to_numpy()
                columns[name] = name
        joint = joint.merge(cuts[cuts.target.eq(target)].drop(columns='target'), on='outer_year', validate='many_to_one')
        for days in [14, 7, 28]:
            for subset in ['all', 'training_P90']:
                ci, blocks, draws = paired_ci(joint, columns, comparisons, days,
                                              annual=(days == 14 and subset == 'all'), subset=subset)
                ci_tables.append(ci)
                block_tables.append(blocks)
                manifests.extend(draws)
    score_table, ci_table = pd.DataFrame(scores), pd.concat(ci_tables, ignore_index=True)
    key_table = ref[[*KEYS, 'custom_year', 'get_season', 'Regime_code', 'CPM', 'CO3']].copy()
    key_table['OOF_CPM_all3spec_finite'] = True
    key_table['OOF_CO3_all3spec_finite'] = True
    outputs = {'独立OOF评分.csv': score_table, '日期块配对CI.csv': ci_table,
               '训练分位阈值.csv': cuts, '配对比较目录.csv': comparisons,
               '日历日期块损失与支持.csv': pd.concat(block_tables, ignore_index=True),
               '重抽样抽签指纹.csv': pd.DataFrame(manifests), '已核双目标OOF键.csv': key_table,
               '历史天气独立日历审计.csv': history_audit,
               '42模型独立审核.csv': pd.DataFrame([{k: v for k, v in a.items() if k != 'artifact_sha256'} for a in audits])}
    # Ensure read-only inputs remained immutable over the whole audit.
    if frozen_protocol(train) != evaluation_protocol:
        raise AssertionError('Frozen evaluation inputs changed mid-run.')
    for desc in descriptors:
        checkpoint = read_json(desc['checkpoint_path'])
        for name, expected in checkpoint['artifact_sha256'].items():
            if sha(Path(desc['checkpoint_path']).parent / name) != expected:
                raise AssertionError('A trained artifact changed during evaluation.')
    for name, frame in outputs.items():
        save_csv(frame, out / name)
    save_json(status, out / '42模型独立审核.json')
    proposed = {
        'status': 'numerical_audit_PASS_pending_root_scientific_acceptance',
        'final_gate_owner': 'root; this file is advisory and is not 第二步验收gate.json',
        'allow_observational_screening': None,
        'verified_source_sha256': sha(SOURCE), 'oof_keys_path': str((out / '已核双目标OOF键.csv').resolve()),
        'oof_keys_sha256': sha(out / '已核双目标OOF键.csv'), 'verified_OOF_keys': len(ref),
        '42_models_hash_replay_chronology_feature_inner_SHAP_PASS': True,
        'mechanism_or_legal_threshold_claims': False, 'actual_WRF_execution_ready': False,
        'pending_root_reviews': ['same-information baseline and target-specific high-tail tradeoffs',
                                 'ALE support, fold stability and conditional interaction heterogeneity',
                                 'source-unit/aggregation uncertainty and episode observation-only scope'],
        'not_new_blind_validation': True, 'automatic_outer_winner_selection': False,
    }
    save_json(proposed, out / 'proposed_gate.json')
    metadata = {**status, 'partial_audit': False, 'models': None,
                'score_rows': len(score_table), 'CI_rows': len(ci_table),
                'unique_OOF_keys': len(ref), 'long_predictions': len(pooled),
                'independent_training_quantile_rule': 'all prior source records, target-specific',
                'P90_empty_blocks_retained': True, 'raw_predictions_clipped': False,
                'SHAP_background': 'native tree_path_dependent model-specific; multiple folds are not one unified response function',
                'CI_scope': 'fixed predictions, unadjusted, not causal and not model-refit uncertainty',
                'output_sha256': {name: sha(out / name) for name in outputs},
                'full_audit_sha256': sha(out / '42模型独立审核.json'),
                'proposed_gate_sha256': sha(out / 'proposed_gate.json'),
                'elapsed_seconds': perf_counter() - started}
    save_json(metadata, out / '独立评价计算元数据.json')
    print('INDEPENDENT_EVALUATION_COMPLETE', len(ref), len(score_table), len(ci_table),
          f'seconds={perf_counter()-started:.1f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=TRAIN)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--protocol-only', action='store_true')
    parser.add_argument('--partial-audit', action='store_true')
    args = parser.parse_args()
    run(args.train, args.out, args.protocol_only, args.partial_audit)
