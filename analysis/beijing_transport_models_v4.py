"""Finite PM-only transport information-set comparison; default registers, no fit.

This producer owns only transport_models. Existing source observations, source
ERA5 assets, earlier models and validation calendars are read-only inputs.
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_name, '1')
from pathlib import Path
import argparse
import ctypes
import gc
import hashlib
import json
import sys
import time
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import beijing_model_training as base
import beijing_blocked_interpolation_v3 as blocked
from beijing_explanations import gpu_lock
import numpy as np
import pandas as pd
import xgboost as xgb

OUT = ROOT / 'outputs/beijing_refinement_20261118/transport_models'
ASSET_DIR = OUT.parent / 'transport_features'
ASSET = ASSET_DIR / 'transport_features_all_source_rows.parquet'
ASSET_PROTOCOL = ASSET_DIR / 'protocol.json'
ASSET_COMPLETE = ASSET_DIR / 'complete.json'
OLD_FORWARD = ROOT / 'outputs/beijing_optimization_20261117/modeling'
OLD_HISTORICAL = ROOT / 'outputs/beijing_optimization_20261117/blocked_interpolation'
OLD_CONTEXT = 'CPM__weather__shared39'
SEED = 20261116
ROUTES = ['matched', 'nested']
TRANSPORT = ['tr_u850_day_mean', 'tr_v850_day_mean', 'tr_omega850_day_mean',
    'tr_src_windcube_prev48', 'tr_src_t_td_prev48', 'tr_src_tp7_mm',
    'tr_src_u700_to_bj_prev48', 'tr_src_upomega700_prev48']
INFOSET = 'original39_plus70_site_plus8transport_117'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    base.save_json(path, value)


def norm(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=base.native))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        default=base.native).encode()).hexdigest()


def ahash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def khash(frame):
    return ahash(pd.util.hash_pandas_object(frame[base.KEYS], index=False).to_numpy())


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g',
        date_format='%Y-%m-%d')


def available_gib():
    if os.name != 'nt':
        return 100.
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
            ('total_phys', ctypes.c_ulonglong), ('avail_phys', ctypes.c_ulonglong),
            ('total_page', ctypes.c_ulonglong), ('avail_page', ctypes.c_ulonglong),
            ('total_virtual', ctypes.c_ulonglong), ('avail_virtual', ctypes.c_ulonglong),
            ('avail_extended', ctypes.c_ulonglong)]
    m = MemoryStatus(); m.length = ctypes.sizeof(m)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail_phys / 1024**3


def prepare_reference():
    data, x, settings = base.prepare()
    setting = deepcopy(next(s for s in settings if s['target'] == 'CPM' and s['spec'] == 'weather'))
    x = x[setting['features']].copy()
    assert x.shape == (127225, 109) and np.isfinite(x.to_numpy()).all()
    assert np.array_equal(data.source_row.to_numpy(), np.arange(len(data)))
    assert int(data.CPM.notna().sum()) == 118344
    assert len(set(setting['features'])) == 109
    setting['groups'].update({'低空气流': TRANSPORT[:2], '低空垂直运动': TRANSPORT[2:3],
        '上游风动力潜势': TRANSPORT[3:4], '上游干燥程度': TRANSPORT[4:5],
        '上游前期降水': TRANSPORT[5:6], '上游朝向北京输送': TRANSPORT[6:7],
        '上游抬升运动': TRANSPORT[7:8]})
    setting.update(features=setting['features'] + TRANSPORT,
        information_set=INFOSET, context='CPM__weather__transport47',
        original_information_set='shared39_plus70_site_109')
    assert len(setting['features']) == 117
    assert sorted(f for fields in setting['groups'].values() for f in fields) == sorted(setting['features'])
    assert not set(['CPM', 'CO3', 'CCO', 'CNO2', 'CSO2', 'Kmeans_cluster', 'Regime_code']) & set(setting['features'])
    calendar = blocked.make_calendar()
    indices = (data.Date - blocked.START).dt.days.to_numpy(dtype=np.int64)
    assert np.array_equal(calendar.Date.to_numpy()[indices], data.Date.to_numpy())
    return data, x, setting, calendar, indices


def candidates(task):
    pairs = [(d, c) for d in [2, 4, 6] for c in [12, 30]] if task == 'forward' else [(d, 30) for d in [2, 4, 6]]
    return [{'id': f'D{d}_C{c}', 'depth': d, 'child': c, 'policy': 'uniform', 'order': i}
        for i, (d, c) in enumerate(pairs)]


def parameters(candidate):
    p = base.params(candidate, 4)
    p.update(device='cuda:0', seed=SEED)
    return p


def split_name(task, outer, inner=None):
    if task == 'forward':
        return 'outer_' + str(outer) if inner is None else 'inner_' + str(inner)
    return 'outer_' + str(outer) + ('' if inner is None else '_inner_' + str(inner))


def row_split(data, calendar, indices, task, outer, inner=None):
    eligible = data.CPM.notna().to_numpy()
    if task == 'forward':
        year = int(outer if inner is None else inner)
        start, stop = base.period(year)
        tr = eligible & data.Date.lt(start).to_numpy()
        te = eligible & data.Date.ge(start).to_numpy() & data.Date.lt(stop).to_numpy()
        roles = np.where(~eligible, 'not_eligible', np.where(tr,
            'train', np.where(te, 'test' if inner is None else 'validation', 'excluded_future')))
        assert data.loc[tr, 'Date'].max() < data.loc[te, 'Date'].min()
    else:
        m = blocked.calendar_masks(calendar, int(outer), None if inner is None else int(inner))
        role = 'test' if inner is None else 'validation'
        tr, te = eligible & m['train'][indices], eligible & m[role][indices]
        dist = blocked.nearest_distance(m[role])
        assert dist[m['train']].min() >= 15
        if inner is None:
            labels = np.where(m['test'][indices], 'test', np.where(m['train'][indices], 'train', 'purged'))
        else:
            labels = np.where(m['excluded_outer'][indices], 'excluded_outer',
                np.where(m['validation'][indices], 'validation', np.where(m['train'][indices], 'train', 'inner_purged')))
        roles = np.where(~eligible, 'not_eligible', labels)
    a, b = np.flatnonzero(tr), np.flatnonzero(te)
    assert len(a) > 1000 and len(b) > 1000 and not np.intersect1d(a, b).size
    return a, b, roles


def baseline_reference(task, outer, data, a, b):
    if task == 'forward':
        folder = OLD_FORWARD / 'outer' / str(outer) / OLD_CONTEXT
        selection = folder / 'selection.json'
        choice = read(selection)['choices']['uniform']
        folder = folder / 'models' / f"{choice['id']}_r{choice['rounds']}_s{SEED}"
    else:
        folder = OLD_HISTORICAL / 'outer' / str(outer) / OLD_CONTEXT
        selection = folder / 'selection.json'
        choice = read(selection)['choice']
    seal_path = folder / 'complete.json'
    old = read(seal_path)
    assert old['choice'] == choice and choice['policy'] == 'uniform'
    original_fields = read(ROOT / 'analysis/beijing_preprocessing_protocol.json')['non_site_weather_predictors']
    original_sites = list(pd.get_dummies(data.Site, prefix='site', dtype=np.float32).columns)
    assert old['setting']['features'] == original_fields + original_sites
    assert old['n_train'] == len(a) and old['n_test'] == len(b)
    assert old['parameters']['seed'] == SEED and old['parameters']['device'] == 'cuda:0'
    if 'train_rows_sha256' in old:
        assert old['train_rows_sha256'] == ahash(data.loc[a, 'source_row'].to_numpy(dtype=np.int64))
    if 'test_rows_sha256' in old:
        assert old['test_rows_sha256'] == ahash(data.loc[b, 'source_row'].to_numpy(dtype=np.int64))
    predicted = pd.read_parquet(folder / 'predictions.parquet', columns=base.KEYS + ['CPM'])
    predicted.Date = pd.to_datetime(predicted.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data.loc[b, base.KEYS + ['CPM']].reset_index(drop=True), predicted, check_exact=True)
    if task == 'forward':
        old_roles = pd.read_parquet(folder / 'split_rows.parquet')
        old_roles.Date = pd.to_datetime(old_roles.Date).dt.as_unit('ns')
        pd.testing.assert_frame_equal(data.loc[a, base.KEYS].reset_index(drop=True),
            old_roles.loc[old_roles.role.eq('train'), base.KEYS].reset_index(drop=True), check_exact=True)
    weights = np.load(folder / 'train_weights.npy')
    assert weights.shape == (len(a),) and np.array_equal(weights, np.ones(len(a)))
    refs = {'selection': selection, 'complete': seal_path, 'prediction': folder / 'predictions.parquet',
        'model': folder / 'model.ubj', 'train_weights': folder / 'train_weights.npy'}
    if task == 'forward':
        refs['split_rows'] = folder / 'split_rows.parquet'
    for filename, expected in old['files'].items():
        assert base.sha(folder / filename) == expected, 'Archived baseline file changed: ' + str(folder / filename)
    return norm({'task': task, 'outer': outer, 'choice': choice, 'parameters': old['parameters'],
        'seed': SEED, 'features': old['setting']['features'],
        'n_train': len(a), 'n_test': len(b), 'train_rows_sha256': ahash(a), 'test_rows_sha256': ahash(b),
        'train_keys_sha256': khash(data.loc[a]), 'test_keys_sha256': khash(data.loc[b]),
        'files': {key: {'path': str(path), 'sha256': base.sha(path)} for key, path in refs.items()}})


def freeze_plan(data, x, setting, calendar, indices, refreeze=False):
    OUT.mkdir(parents=True, exist_ok=True)
    asset_protocol = read(ASSET_PROTOCOL)
    assert asset_protocol['feature_columns'] == TRANSPORT
    assert asset_protocol['source_sha256'] == base.sha(base.SOURCE)
    asset_key_hash = hashlib.sha256(data[base.KEYS].to_json(date_format='iso', orient='records').encode()).hexdigest()
    assert asset_protocol['source_key_sha256'] == asset_key_hash
    splits, baseline, summaries = {}, {}, []
    for task in ['forward', 'historical']:
        pairs = ([(y, None) for y in range(2018, 2025)] + [(0, y) for y in range(2016, 2024)]) if task == 'forward' else [(o, i) for o in range(5) for i in [None, 0, 1, 2]]
        for outer, inner in pairs:
            a, b, roles = row_split(data, calendar, indices, task, outer, inner)
            name = split_name(task, outer, inner)
            folder = OUT / 'splits' / task / name; folder.mkdir(parents=True, exist_ok=True)
            npz = folder / 'indices.npz'; role_path = folder / 'roles.parquet'
            if npz.exists():
                old = np.load(npz)
                np.testing.assert_array_equal(a, old['train']); np.testing.assert_array_equal(b, old['test'])
            else:
                np.savez_compressed(npz, train=a, test=b)
            f = data[base.KEYS].copy(); f['eligible_PM'] = data.CPM.notna(); f['role'] = roles
            if role_path.exists():
                pd.testing.assert_frame_equal(f, pd.read_parquet(role_path), check_exact=True)
            else:
                f.to_parquet(role_path, index=False)
            identity = {'n_train': len(a), 'n_test': len(b), 'train_rows_sha256': ahash(a),
                'test_rows_sha256': ahash(b), 'train_keys_sha256': khash(data.loc[a]), 'test_keys_sha256': khash(data.loc[b]),
                'indices_path': str(npz), 'indices_sha256': base.sha(npz),
                'roles_path': str(role_path), 'roles_sha256': base.sha(role_path)}
            splits[task + '/' + name] = identity
            summaries.append({'task': task, 'name': name, **identity})
            if inner is None:
                baseline[task + '/' + str(outer)] = baseline_reference(task, outer, data, a, b)
    ref = data[base.KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']].copy()
    path = OUT / 'reference_rows.parquet'
    if path.exists():
        pd.testing.assert_frame_equal(ref, pd.read_parquet(path), check_exact=True)
    else:
        ref.to_parquet(path, index=False)
    p = norm({'version': 'beijing-transport-models-v4-20261118', 'producer_sha256': base.sha(__file__),
        'source_path': str(base.SOURCE), 'source_sha256': base.sha(base.SOURCE),
        'source_rows': len(data), 'eligible_PM_rows': 118344, 'forward_OOF_PM_rows': 84367,
        'source_keys_sha256': khash(data), 'source_keys_json_records_sha256': asset_key_hash,
        'reference_rows_sha256': base.sha(path),
        'original_design_matrix': {'shape': list(x.shape), 'columns': list(x.columns), 'dtype': 'float32', 'values_sha256': ahash(x.to_numpy(dtype=np.float32))},
        'new_information_set': INFOSET, 'new_feature_columns': setting['features'], 'setting': setting,
        'transport_feature_columns': TRANSPORT, 'transport_asset_expected_path': str(ASSET),
        'transport_asset_protocol_path': str(ASSET_PROTOCOL), 'transport_asset_protocol_file_sha256': base.sha(ASSET_PROTOCOL),
        'transport_asset_protocol_signature': asset_protocol['protocol_sha256'],
        'transport_missingness': 'No new-feature NaN row deletion or imputation. Native XGBoost missing branches. Eligibility depends only on original observed CPM.',
        'routes': ROUTES, 'matched': 'Twelve actual outer fits with archived original39 uniform per-fold parameters, seed, rounds, train/test station-day keys; append8 transport columns only.',
        'nested': 'Twelve separate actual outer fits, plus own new117-feature inner search. No archived inner curves reused.',
        'candidate_catalog': {t: candidates(t) for t in ['forward', 'historical']},
        'parameters_by_task_candidate': {t: {c['id']: parameters(c) for c in candidates(t)} for t in ['forward', 'historical']},
        'budgets': [1000, 2000, 4000], 'extension_rule': 'If inner winner round>=budget-50, refit every candidate/all inner splits at next common budget; maximum4000.',
        'selection': 'Equal mean original-unit RMSE across two prior-year or three purged-month inner splits at same round. Tie by candidate order, then earliest round. No outer scores used.',
        'forward_rule': 'Seven research years2018..2024, each March1 to nextMarch1; all earlier labelled dates training; inner years outer-2 and outer-1. Identical inner-year fits cached.',
        'historical_rule': 'Five immutable monthly outer and three inner folds; all3653 calendar days, purge14 days from both test and validation. Historical interpolation permits earlier/later dates.',
        'baseline_references': baseline, 'splits': splits, 'seed': SEED,
        'target': 'Untransformed original CPM concentration, ug/m3; objective reg:squarederror',
        'weights': 'Every allowed original labelled station-day has weight1; no station averaging.',
        'information_comparison': 'Original39+70 site versus original39+70site+8transport. Appended columns change colsample paths, so matched is an information-set route comparison, not a deterministic isolated causal effect.',
        'no_clustering_predictor': True, 'no_pollution_predictor': True,
        'cluster_link': 'Existing seasonal WS/circular wind/BLH Kmeans unchanged; new models may be described within those fixed labels after evaluation.',
        'prior_test_use': 'Hypothesis motivated by inspected archived temporal diagnostics; reused outer years are repeated temporal benchmarking, not a newly untouched prospective holdout.',
        'run_gate': 'Explicit --run --scheduled-by-parent plus independent producer preflight and independent asset QA passed. Registration does not fit. GPU uses shared lock.',
        'dependencies_sha256': {str(Path(m.__file__)): base.sha(m.__file__) for m in [base, blocked]},
        'old_results_unchanged': True,
        'runtime': {'python': sys.version.split()[0], 'xgboost': xgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}})
    p['signature'] = digest(p)
    protocol_path = OUT / 'protocol.json'
    if protocol_path.exists() and read(protocol_path) != p:
        assert refreeze and not list((OUT / 'inner').rglob('complete.json')) and not list((OUT / 'outer').rglob('complete.json')), 'Changed protocol requires --refreeze-before-fits and zero completed fits.'
        prior = read(protocol_path)
        save(OUT / ('protocol_before_review_' + prior['signature'][:12] + '.json'), prior)
    save(protocol_path, p)
    write_csv(pd.DataFrame(summaries), OUT / 'split_counts_and_key_hashes.csv')
    save(OUT / 'registration_complete.json', {'status': 'registered_no_fits', 'signature': p['signature'],
        'producer_sha256': p['producer_sha256'], 'split_count': len(splits), 'matched_outer_fits_planned': 12,
        'nested_outer_fits_planned': 12, 'source_rows': len(data), 'eligible_PM_rows': 118344,
        'asset_present': ASSET.exists(), 'no_model_training_in_registration': True})
    return p


def bind_asset(data, x, setting, p):
    if not ASSET.exists() or not ASSET_COMPLETE.exists():
        save(OUT / 'readiness.json', {'status': 'waiting_for_complete_source_asset', 'signature': p['signature'],
            'model_fits_started': False, 'expected_asset': str(ASSET)})
        return None, None
    assert base.sha(ASSET_PROTOCOL) == p['transport_asset_protocol_file_sha256']
    transport = pd.read_parquet(ASSET)
    transport.Date = pd.to_datetime(transport.Date).dt.as_unit('ns')
    assert len(transport) == 127225 and not transport.duplicated(base.KEYS).any()
    pd.testing.assert_frame_equal(data[base.KEYS], transport[base.KEYS], check_exact=True)
    assert all(f in transport for f in TRANSPORT)
    new = x.copy()
    for field in TRANSPORT:
        values = transport[field].to_numpy(dtype=np.float32)
        assert not np.isinf(values).any(), 'Infinite transport value: ' + field
        new[field] = values
    assert new.shape == (127225, 117) and list(new.columns) == setting['features']
    assert np.array_equal(new.iloc[:, :109].to_numpy(), x.to_numpy())
    binding = norm({'protocol_signature': p['signature'], 'source_sha256': p['source_sha256'],
        'asset_path': str(ASSET), 'asset_sha256': base.sha(ASSET), 'asset_protocol_sha256': base.sha(ASSET_PROTOCOL),
        'producer_complete_sha256': base.sha(ASSET_COMPLETE), 'keys_sha256': khash(transport),
        'shape': list(new.shape), 'columns': list(new.columns), 'dtype': 'float32',
        'values_sha256': ahash(new.to_numpy(dtype=np.float32)),
        'missing_by_feature': {f: int(new[f].isna().sum()) for f in TRANSPORT},
        'eligible_PM_rows': int(data.CPM.notna().sum()),
        'eligible_PM_with_any_transport_NaN': int((data.CPM.notna() & new[TRANSPORT].isna().any(axis=1)).sum()),
        'row_deletion_or_imputation': False})
    binding['signature'] = digest(binding)
    bp = OUT / 'asset_binding.json'
    if bp.exists():
        assert read(bp) == binding, 'Bound transport asset changed.'
    else:
        save(bp, binding)
    mp = OUT / 'design_matrix.parquet'
    if mp.exists():
        pd.testing.assert_frame_equal(new, pd.read_parquet(mp), check_exact=True)
    else:
        new.to_parquet(mp, index=False)
    save(OUT / 'readiness.json', {'status': 'asset_bound_awaiting_independent_QA_and_parent_schedule',
        'signature': p['signature'], 'asset_binding_signature': binding['signature'], 'model_fits_started': False})
    return new, binding


def assert_qa(path, kind, p, binding):
    assert path is not None and Path(path).exists(), 'Missing independent ' + kind + ' QA.'
    q = read(path)
    assert q['status'] == 'passed', 'Independent QA has not passed: ' + str(path)
    assert q['source_sha256'] == p['source_sha256']
    if kind == 'producer':
        assert q['protocol_signature'] == p['signature']
        assert q['producer_sha256'] == p['producer_sha256'] == base.sha(__file__)
    else:
        assert q['asset_sha256'] == binding['asset_sha256']
    return {'path': str(Path(path).resolve()), 'sha256': base.sha(path), 'kind': kind}


def fit_inner(data, x, setting, calendar, indices, task, outer, inner, c, budget, p, binding):
    name = split_name(task, outer, inner)
    folder = OUT / 'inner' / task / name / c['id'] / ('b' + str(budget)); folder.mkdir(parents=True, exist_ok=True)
    seal = folder / 'complete.json'
    if seal.exists():
        m = read(seal)
        assert m['signature'] == p['signature'] and m['asset_binding_signature'] == binding['signature']
        assert m['candidate'] == c and m['budget'] == budget
        for filename, expected in m['files'].items():
            assert base.sha(folder / filename) == expected
        return m
    a, b, _ = row_split(data, calendar, indices, task, outer, inner)
    y = data.loc[b, 'CPM'].to_numpy(dtype=np.float64); history = {}
    def evaluate(pred, dm):
        return 'original_unit_RMSE', float(np.sqrt(np.mean(np.square(np.asarray(pred, dtype=np.float64) - y))))
    while available_gib() < 2.5:
        time.sleep(20)
    started = time.perf_counter()
    with gpu_lock():
        train = xgb.DMatrix(x.loc[a], label=data.loc[a, 'CPM'], weight=np.ones(len(a)), nthread=4)
        valid = xgb.DMatrix(x.loc[b], label=y, nthread=4)
        model = xgb.train(parameters(c), train, num_boost_round=budget, evals=[(valid, 'validation')],
            custom_metric=evaluate, evals_result=history, verbose_eval=False)
    curve = np.asarray(history['validation']['original_unit_RMSE'], dtype=np.float64)
    assert curve.shape == (budget,) and np.isfinite(curve).all() and model.num_boosted_rounds() == budget
    model.save_model(folder / 'model.ubj')
    (folder / 'native_config.json').write_text(model.save_config(), encoding='utf-8')
    np.savez_compressed(folder / 'curves.npz', RMSE=curve)
    m = norm({'signature': p['signature'], 'asset_binding_signature': binding['signature'], 'task': task,
        'split_name': name, 'candidate': c, 'budget': budget, 'parameters': parameters(c),
        'information_set': INFOSET, 'features': list(x.columns), 'n_train': len(a), 'n_validation': len(b),
        'train_rows_sha256': ahash(a), 'validation_rows_sha256': ahash(b),
        'train_keys_sha256': khash(data.loc[a]), 'validation_keys_sha256': khash(data.loc[b]),
        'train_target_float32_sha256': ahash(data.loc[a, 'CPM'].to_numpy(dtype=np.float32)),
        'weights_sha256': ahash(np.ones(len(a))), 'source_sha256': p['source_sha256'],
        'seconds': time.perf_counter() - started,
        'files': {f: base.sha(folder / f) for f in ['model.ubj', 'native_config.json', 'curves.npz']}})
    save(seal, m)
    save(OUT / 'progress.json', {'stage': 'nested_inner', 'task': task, 'split': name, 'candidate': c['id'],
        'budget': budget, 'seconds': m['seconds'], 'updated_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    print('TRANSPORT_INNER', task, name, c['id'], budget, round(m['seconds'], 2), flush=True)
    del model, train, valid; gc.collect()
    return m


def select_nested(data, x, setting, calendar, indices, task, outer, p, binding):
    inner_ids = [int(outer) - 2, int(outer) - 1] if task == 'forward' else [0, 1, 2]
    budget = 1000
    while True:
        rows, sources, means = [], [], []
        for c in candidates(task):
            curves = []
            for inner in inner_ids:
                m = fit_inner(data, x, setting, calendar, indices, task, outer, inner, c, budget, p, binding)
                folder = OUT / 'inner' / task / m['split_name'] / c['id'] / ('b' + str(budget))
                curves.append(np.load(folder / 'curves.npz')['RMSE'])
                sources.append({'candidate': c['id'], 'inner': inner, 'path': str(folder / 'curves.npz'),
                    'sha256': base.sha(folder / 'curves.npz'), 'seal_sha256': base.sha(folder / 'complete.json')})
            assert all(len(v) == budget for v in curves)
            mean = np.mean(np.stack(curves), axis=0); means.append(mean)
            j = int(np.argmin(mean))
            rows.append({'candidate': c, 'rounds': j + 1, 'score': float(mean[j]), 'budget': budget,
                'contributors_per_round': len(inner_ids), 'inner_scores': [float(v[j]) for v in curves]})
        rows.sort(key=lambda z: (z['score'], z['candidate']['order'], z['rounds']))
        if rows[0]['rounds'] < budget - 50 or budget == 4000:
            folder = OUT / 'selection' / task / str(outer); folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / 'mean_curves.npz', RMSE=np.stack(means),
                candidate_ids=[c['id'] for c in candidates(task)], contributors=np.full(budget, len(inner_ids), dtype=np.int16))
            meta = norm({'signature': p['signature'], 'asset_binding_signature': binding['signature'],
                'task': task, 'outer': outer, 'choice': rows[0], 'candidates': rows, 'budget': budget,
                'inner_ids': inner_ids, 'sources': sources, 'uses_outer_errors': False,
                'mean_curves_sha256': base.sha(folder / 'mean_curves.npz')})
            save(folder / 'selection.json', meta)
            return rows[0], meta
        budget *= 2


def fit_outer(data, x, setting, calendar, indices, task, outer, route, choice, meta, p, binding):
    folder = OUT / 'outer' / task / str(outer) / route; folder.mkdir(parents=True, exist_ok=True)
    seal = folder / 'complete.json'
    if seal.exists():
        old = read(seal)
        assert old['signature'] == p['signature'] and old['asset_binding_signature'] == binding['signature']
        assert old['choice'] == choice and old['selection_metadata'] == meta
        for filename, expected in old['files'].items():
            assert base.sha(folder / filename) == expected
        return old
    a, b, _ = row_split(data, calendar, indices, task, outer)
    reference = p['baseline_references'][task + '/' + str(outer)]
    assert reference['train_rows_sha256'] == ahash(a) and reference['test_rows_sha256'] == ahash(b)
    params = reference['parameters'] if route == 'matched' else parameters(choice['candidate'])
    rounds = int(choice['rounds'])
    while available_gib() < 2.5:
        time.sleep(20)
    started = time.perf_counter()
    with gpu_lock():
        train = xgb.DMatrix(x.loc[a], label=data.loc[a, 'CPM'], weight=np.ones(len(a)), nthread=4)
        model = xgb.train(params, train, num_boost_round=rounds)
        test = xgb.DMatrix(x.loc[b], nthread=4); prediction = model.predict(test)
    assert model.num_boosted_rounds() == rounds and np.isfinite(prediction).all()
    model.save_model(folder / 'model.ubj')
    (folder / 'native_config.json').write_text(model.save_config(), encoding='utf-8')
    np.save(folder / 'train_weights.npy', np.ones(len(a)))
    f = data.loc[b, base.KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']].copy().reset_index(drop=True)
    f['prediction'] = prediction; f['task'] = task; f['outer_fold'] = outer
    f['route'] = route; f['information_set'] = INFOSET
    f.to_parquet(folder / 'predictions.parquet', index=False)
    save(folder / 'selection.json', meta)
    m = norm({'status': 'complete', 'signature': p['signature'], 'asset_binding_signature': binding['signature'],
        'task': task, 'outer': outer, 'route': route, 'choice': choice, 'selection_metadata': meta,
        'parameters': params, 'features': list(x.columns), 'information_set': INFOSET,
        'source_sha256': p['source_sha256'], 'asset_sha256': binding['asset_sha256'],
        'n_train': len(a), 'n_test': len(b), 'train_rows_sha256': ahash(a), 'test_rows_sha256': ahash(b),
        'train_keys_sha256': khash(data.loc[a]), 'test_keys_sha256': khash(data.loc[b]),
        'train_target_float32_sha256': ahash(data.loc[a, 'CPM'].to_numpy(dtype=np.float32)),
        'baseline_reference': reference, 'seconds': time.perf_counter() - started,
        'files': {f: base.sha(folder / f) for f in ['model.ubj', 'native_config.json', 'train_weights.npy', 'predictions.parquet', 'selection.json']}})
    save(seal, m)
    save(OUT / 'progress.json', {'stage': 'outer', 'task': task, 'outer': outer, 'route': route,
        'rounds': rounds, 'seconds': m['seconds'], 'updated_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    print('TRANSPORT_OUTER', task, outer, route, rounds, round(m['seconds'], 2), flush=True)
    del model, train, test; gc.collect()
    return m


def metrics(y, prediction):
    m = base.metrics(y, prediction)
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    r = float(np.corrcoef(y, prediction)[0, 1]) if len(y) > 1 and np.std(y) > 0 and np.std(prediction) > 0 else None
    return {**m, 'Pearson_r': r, 'Pearson_r_squared': r*r if r is not None else None}


def assemble(data, task, p, binding):
    outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
    expected_rows = 84367 if task == 'forward' else 118344
    expect = data.loc[data.CPM.notna() & (data.custom_year.between(2018, 2024) if task == 'forward' else True)]
    frames, rows = {}, []
    for route in ROUTES + ['original39_uniform']:
        parts = []
        for outer in outer_ids:
            if route == 'original39_uniform':
                path = p['baseline_references'][task + '/' + str(outer)]['files']['prediction']['path']
                f = pd.read_parquet(path); f['outer_fold'] = outer
            else:
                f = pd.read_parquet(OUT / 'outer' / task / str(outer) / route / 'predictions.parquet')
            f['route'] = route; f['task'] = task
            parts.append(f[base.KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'prediction', 'outer_fold', 'route', 'task']])
        frame = pd.concat(parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert len(frame) == expected_rows and not frame.duplicated(base.KEYS).any()
        pd.testing.assert_frame_equal(expect[base.KEYS + ['CPM']].reset_index(drop=True), frame[base.KEYS + ['CPM']], check_exact=True)
        assert np.isfinite(frame.prediction).all()
        frame['information_set'] = INFOSET if route in ROUTES else 'original39_plus70_site_109'
        frame.to_parquet(OUT / (task + '_' + route + '_OOF.parquet'), index=False)
        frames[route] = frame
        groups = [('all_eligible', 'all', frame),
            ('forward2018_2024_common', 'all', frame.loc[frame.custom_year.between(2018, 2024)]),
            *[('season', str(k), v) for k, v in frame.groupby('get_season')],
            *[('research_year', str(k), v) for k, v in frame.groupby('custom_year')],
            *[('outer_fold', str(k), v) for k, v in frame.groupby('outer_fold')]]
        for scope, group, part in groups:
            rows.append({'task': task, 'route': route, 'information_set': frame.information_set.iloc[0],
                'scope': scope, 'group': group, **metrics(part.CPM, part.prediction)})
    write_csv(pd.DataFrame(rows), OUT / (task + '_metrics.csv'))
    joint = frames['original39_uniform'][base.KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'outer_fold']].copy()
    for route, frame in frames.items():
        assert khash(frame) == khash(joint)
        joint['prediction_' + route] = frame.prediction.to_numpy()
    joint.to_parquet(OUT / (task + '_paired_predictions.parquet'), index=False)
    save(OUT / (task + '_training_complete.json'), {'status': 'complete', 'signature': p['signature'],
        'asset_binding_signature': binding['signature'], 'task': task, 'rows_per_route': expected_rows,
        'actual_outer_fits': len(outer_ids) * 2, 'routes': ROUTES, 'no_outer_error_selection': True,
        'OOF_sha256': {r: base.sha(OUT / (task + '_' + r + '_OOF.parquet')) for r in frames},
        'metrics_sha256': base.sha(OUT / (task + '_metrics.csv')),
        'paired_predictions_sha256': base.sha(OUT / (task + '_paired_predictions.parquet'))})


def run(data, x, setting, calendar, indices, p, binding, tasks, gates):
    save(OUT / 'authorized_run_inputs.json', {'protocol_signature': p['signature'],
        'asset_binding_signature': binding['signature'], 'independent_QA': gates,
        'parent_schedule_explicit': True, 'started_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    for task in tasks:
        outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
        for outer in outer_ids:
            reference = p['baseline_references'][task + '/' + str(outer)]
            c = reference['choice']
            matched = {'candidate': {k: c[k] for k in ['id', 'depth', 'child', 'policy', 'order']},
                'rounds': int(c['rounds']), 'archived_budget': int(c['budget']), 'selection_origin': 'archived_original39_uniform'}
            meta = {'protocol_signature': p['signature'], 'uses_new_outer_errors': False,
                'selection_origin': 'archived_original39_uniform', 'baseline_reference': reference}
            fit_outer(data, x, setting, calendar, indices, task, outer, 'matched', matched, meta, p, binding)
            choice, meta = select_nested(data, x, setting, calendar, indices, task, outer, p, binding)
            fit_outer(data, x, setting, calendar, indices, task, outer, 'nested', choice, meta, p, binding)
        assemble(data, task, p, binding)
        print('TRANSPORT_TASK_COMPLETE', task, flush=True)
    if all((OUT / (t + '_training_complete.json')).exists() for t in ['forward', 'historical']):
        seals = list((OUT / 'outer').rglob('complete.json'))
        assert len(seals) == 24
        save(OUT / 'training_complete.json', {'status': 'complete', 'signature': p['signature'],
            'asset_binding_signature': binding['signature'], 'actual_outer_fits': 24,
            'actual_inner_fits': len(list((OUT / 'inner').rglob('complete.json'))),
            'source_rows': 127225, 'eligible_PM_rows': 118344, 'forward_OOF_PM_rows': 84367,
            'matched_and_nested_separate_actual_fits': True, 'no_old_output_overwritten': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--scheduled-by-parent', action='store_true')
    parser.add_argument('--review-qa', type=Path)
    parser.add_argument('--asset-qa', type=Path)
    parser.add_argument('--refreeze-before-fits', action='store_true')
    parser.add_argument('--tasks', nargs='+', choices=['forward', 'historical'], default=['forward', 'historical'])
    args = parser.parse_args()
    data, x, setting, calendar, indices = prepare_reference()
    p = freeze_plan(data, x, setting, calendar, indices, args.refreeze_before_fits)
    x_new, binding = bind_asset(data, x, setting, p)
    print('TRANSPORT_REGISTERED_NO_FIT', p['signature'], 'asset_bound=' + str(binding is not None), flush=True)
    if args.run:
        assert args.scheduled_by_parent, 'Root must explicitly schedule GPU training after independent reviews.'
        assert binding is not None, 'Complete transport asset not yet available.'
        gates = [assert_qa(args.review_qa, 'producer', p, binding), assert_qa(args.asset_qa, 'asset', p, binding)]
        run(data, x_new, setting, calendar, indices, p, binding, args.tasks, gates)
