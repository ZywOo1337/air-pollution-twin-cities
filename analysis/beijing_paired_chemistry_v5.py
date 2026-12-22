"""Four common-key information sets, with all A outer configurations locked.

Default invocation registers ZERO fits. Every route, including weather_common,
requires its own actual common-training-cohort fit after independent preflight
and explicit parent scheduling. No new inner search or old-model substitution.
"""
from __future__ import annotations
import os
for _name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_name, '2')
from pathlib import Path
import sys, json, hashlib, argparse, gc, time, ctypes
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
import beijing_model_training as base
from beijing_explanations import gpu_lock
import numpy as np
import pandas as pd
import xgboost as xgb

AB = ROOT/'outputs/beijing_refinement_20261118'
OUT = AB/'paired_chemistry_models'
CLUSTERS = ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
GASES = ['CCO', 'CNO2', 'CSO2']
CHEMISTRY = ['CO3', *GASES]
ROUTES = ['weather_common', 'with_O3', 'with_gases', 'with_gases_O3']
SEED = 20261116
STATES = ['neither_high', 'PM_only_high', 'O3_only_high', 'joint_high']
WORKER_MIN_GIB = 2.5
ROOT_START_MIN_GIB = 3.5


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    base.save_json(path, value)


def norm(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=base.native))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=base.native).encode()).hexdigest()


def ahash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def khash(frame):
    return ahash(pd.util.hash_pandas_object(frame[base.KEYS], index=False).to_numpy())


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', float_format='%.12g')


def available_gib():
    if os.name != 'nt':
        return 100.
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in ['total', 'available', 'page', 'page_available',
                        'virtual', 'virtual_available', 'extended']]]
    status = Memory(); status.length = ctypes.sizeof(status)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available/1024**3


def normalize_path(path):
    return os.path.normcase(str(Path(path).resolve()))


def memory_observation():
    result = {'utc': pd.Timestamp.now(tz='UTC').isoformat(), 'available_GiB': available_gib()}
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('page_fault_count', ctypes.c_ulong),
                        *[(name, ctypes.c_size_t) for name in ['peak_working_set', 'working_set',
                            'peak_paged_pool', 'paged_pool', 'peak_nonpaged_pool', 'nonpaged_pool',
                            'pagefile_usage', 'peak_pagefile_usage']]]
        counters = Counters(); counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = ctypes.c_void_p
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        assert get_memory(process(), ctypes.byref(counters), ctypes.sizeof(counters))
        result.update(working_set_bytes=int(counters.working_set), peak_working_set_bytes=int(counters.peak_working_set))
    return result


def prepare():
    data, x, settings = base.prepare()
    original = deepcopy(next(s for s in settings if s['target'] == 'CPM' and s['spec'] == 'weather'))
    weather = original['features']
    x = x[weather].copy()
    gases = pd.read_parquet(base.SOURCE, columns=['Date', 'Site', *GASES]).sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    gases.Date = pd.to_datetime(gases.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[['Date', 'Site']], gases[['Date', 'Site']], check_exact=True)
    assert len(data) == 127225 and x.shape == (127225, 109) and np.isfinite(x.to_numpy()).all()
    x['CO3'] = data.CO3.to_numpy(dtype=np.float32)
    for feature in GASES:
        data[feature] = gases[feature].to_numpy()
        x[feature] = gases[feature].to_numpy(dtype=np.float32)
    assert x.shape == (127225, 113) and not np.isinf(x.to_numpy()).any()
    common = (data.CPM.notna() & data.CO3.notna()).to_numpy()
    assert int(common.sum()) == 115891
    assert int((common & data.custom_year.between(2018, 2024).to_numpy()).sum()) == 82991
    assert not set(['source_ozone_extreme_review', 'Regime_code', 'Kmeans_cluster']) & set(x.columns)
    labels = pd.read_parquet(CLUSTERS, columns=['Date', 'Site', 'Regime_code'])
    labels.Date = pd.to_datetime(labels.Date).dt.as_unit('ns')
    assert not labels.duplicated(['Date', 'Site']).any() and labels.Regime_code.nunique() == 8
    keys = data[base.KEYS].copy()
    data = data.merge(labels, on=['Date', 'Site'], how='left', sort=False, validate='one_to_one')
    pd.testing.assert_frame_equal(data[base.KEYS], keys, check_exact=True)
    assert data.Regime_code.notna().all()
    state = np.full(len(data), None, dtype=object)
    p = data.CPM.to_numpy() > 75
    o = data.CO3.to_numpy() > 160
    state[common & ~p & ~o] = STATES[0]
    state[common & p & ~o] = STATES[1]
    state[common & ~p & o] = STATES[2]
    state[common & p & o] = STATES[3]
    data['fixed_pollution_state'] = state
    for feature in GASES:
        data['missing_'+feature] = data[feature].isna()
    return data, x, original, common


def settings(original):
    additions = {'weather_common': [], 'with_O3': ['CO3'], 'with_gases': GASES,
                 'with_gases_O3': CHEMISTRY}
    chemistry_groups = {'同日O₃': ['CO3'], 'CO协变量': ['CCO'], 'NO2协变量': ['CNO2'], 'SO2协变量': ['CSO2']}
    result = {}
    for route in ROUTES:
        groups = deepcopy(original['groups'])
        for group, fields in chemistry_groups.items():
            if fields[0] in additions[route]:
                groups[group] = fields
        features = original['features']+additions[route]
        assert sorted(f for fs in groups.values() for f in fs) == sorted(features)
        assert 'CPM' not in features and not any(f.startswith('tr_') for f in features)
        result[route] = {'route': route, 'features': features, 'n_features': len(features), 'groups': groups,
                         'information_set': 'common_PM_O3_'+route,
                         'n_original_weather_and_control_features': 109, 'same_day_co_pollutants': additions[route]}
    assert [len(result[r]['features']) for r in ROUTES] == [109, 110, 112, 113]
    return result


def audited_A():
    p = read(AB/'protocol.json')
    assert p['source_sha256'] == base.sha(base.SOURCE)
    assert p['producer_sha256'] == base.sha(ROOT/'analysis/beijing_refinement_v4.py')
    for path, expected in p['dependencies_sha256'].items():
        assert base.sha(path) == expected
    top = read(AB/'evaluation/complete.json')
    assert top['status'] == 'passed' and top['signature'] == p['signature'] and top['sequential_children_exited'] is True
    reports = {}
    for task in ['forward', 'historical']:
        path = AB/'evaluation'/task/'independent_evaluation_complete.json'
        report = read(path)
        assert top['task_reports'][task] == base.sha(path)
        assert report['status'] == 'passed' and report['task'] == task and report['signature'] == p['signature']
        assert report['protocol_sha256'] == base.sha(AB/'protocol.json') and report['producer_sha256'] == p['producer_sha256']
        for name, value in report['outputs_sha256'].items():
            assert base.sha(path.parent/name) == value
        reports[task] = {'path': str(path), 'sha256': base.sha(path), 'report': report,
                         'bindings': {normalize_path(f): h for f, h in report['predictor_inputs_and_prediction_bindings'].items()}}
    return p, reports


def locked_A(task, outer, data, original, common, p, reports):
    name = 'outer_'+str(outer)
    split = p['splits'][task+'/'+name]
    assert base.sha(split['path']) == split['sha256']
    with np.load(split['path']) as source:
        original_train, original_test = source['train'], source['test']
    assert ahash(original_train) == split['train_rows_sha256'] and ahash(original_test) == split['test_rows_sha256']
    train = original_train[common[original_train]]
    test = original_test[common[original_test]]
    directory = AB/'outer'/task/str(outer)/'leafwise_XGB'
    metadata = read(directory/'complete.json')
    assert metadata['status'] == 'complete' and metadata['signature'] == p['signature']
    assert metadata['task'] == task and metadata['outer'] == outer
    assert metadata['choice']['candidate']['family'] == 'leafwise_XGB' and metadata['baseline_path'] is None
    assert metadata['features'] == original['features']
    assert metadata['train_rows_sha256'] == ahash(original_train) and metadata['test_rows_sha256'] == ahash(original_test)
    params = metadata['parameters']
    assert params['seed'] == SEED and params['device'] == 'cuda:0' and params['nthread'] == 4
    assert params['grow_policy'] == 'lossguide' and params['max_leaves'] == metadata['choice']['candidate']['leaves']
    assert p['weights'] == 'all allowed training station-days weight1'
    bindings = reports[task]['bindings']
    for name in ['model.ubj', 'predictions.parquet']:
        path = directory/name
        assert base.sha(path) == metadata['files'][name] == bindings[normalize_path(path)]
    old = pd.read_parquet(directory/'predictions.parquet', columns=base.KEYS+['CPM'])
    old.Date = pd.to_datetime(old.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data.loc[original_test, base.KEYS+['CPM']].reset_index(drop=True), old, check_exact=True)
    record = {'task': task, 'outer': int(outer), 'A_protocol_signature': p['signature'],
              'A_protocol_sha256': base.sha(AB/'protocol.json'), 'A_outer_complete_path': str(directory/'complete.json'),
              'A_outer_complete_sha256': base.sha(directory/'complete.json'),
              'A_native_model_path': str(directory/'model.ubj'), 'A_native_model_sha256': base.sha(directory/'model.ubj'),
              'A_prediction_path': str(directory/'predictions.parquet'), 'A_prediction_sha256': base.sha(directory/'predictions.parquet'),
              'A_independent_audit_path': reports[task]['path'], 'A_independent_audit_sha256': reports[task]['sha256'],
              'choice': metadata['choice'], 'parameters': params, 'rounds': int(metadata['choice']['rounds']), 'seed': SEED,
              'weights': 'Original A and all new routes are unit-weighted; common training sets have different row counts from A',
              'A_original_training_weights_allones_sha256': ahash(np.ones(len(original_train))),
              'common_training_weights_allones_sha256': ahash(np.ones(len(train))),
              'A_original_n_train': len(original_train), 'A_original_n_test': len(original_test),
              'common_n_train': len(train), 'common_n_test': len(test),
              'common_train_rows_sha256': ahash(train), 'common_test_rows_sha256': ahash(test),
              'common_train_keys_sha256': khash(data.loc[train]), 'common_test_keys_sha256': khash(data.loc[test])}
    return train, test, record


def data_reports(data, x, common):
    records, extremes, states = [], [], []
    for cohort, mask in [('all_source', np.ones(len(data), dtype=bool)), ('common_PM_O3', common)]:
        for year in sorted(data.custom_year.unique()):
            keep = mask & data.custom_year.eq(year).to_numpy()
            part = data.loc[keep]
            for feature in x:
                value = x.loc[keep, feature]
                records.append({'cohort': cohort, 'research_year': int(year), 'feature': feature, 'n_rows': len(part),
                    'n_dates': int(part.Date.nunique()), 'n_missing': int(value.isna().sum()),
                    'n_infinite': int(np.isinf(value.to_numpy()).sum()),
                    'min_observed': None if value.isna().all() else float(value.min()),
                    'max_observed': None if value.isna().all() else float(value.max())})
            extremes.append({'cohort': cohort, 'research_year': int(year), 'n_rows': len(part),
                'n_source_ozone_extreme_review': int(part.source_ozone_extreme_review.eq(True).sum()),
                'PM_max': float(part.CPM.max()), 'O3_max': float(part.CO3.max()),
                'gas_missing_any': int(part[GASES].isna().any(axis=1).sum()), 'flagged_rows_deleted': 0})
    whole = data.loc[common]
    for scope, label, part in [('all', 'all', whole),
            *[('research_year', str(k), v) for k, v in whole.groupby('custom_year', observed=True)],
            *[('Regime_code', str(k), v) for k, v in whole.groupby('Regime_code', observed=True)]]:
        for state in STATES:
            sub = part.loc[part.fixed_pollution_state.eq(state)]
            states.append({'scope': scope, 'group': label, 'state': state, 'n': len(sub),
                'n_dates': int(sub.Date.nunique()), 'n_sites': int(sub.Site.nunique()),
                'fraction_rows_within_scope': len(sub)/len(part),
                'PM_mean': float(sub.CPM.mean()) if len(sub) else None,
                'O3_mean': float(sub.CO3.mean()) if len(sub) else None})
    write_csv(pd.DataFrame(records), OUT/'feature_missingness_and_ranges_by_year.csv')
    write_csv(pd.DataFrame(extremes), OUT/'source_extreme_flags_by_year.csv')
    write_csv(pd.DataFrame(states), OUT/'fixed_four_state_source_description.csv')


def freeze(data, x, original, common, refreeze=False, correction_note=None):
    OUT.mkdir(parents=True, exist_ok=True)
    a_protocol, audits = audited_A()
    route_settings = settings(original)
    configurations, splits, coverage = {}, {}, {'forward': [], 'historical': []}
    for task in ['forward', 'historical']:
        outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
        for outer in outer_ids:
            train, test, configuration = locked_A(task, outer, data, original, common, a_protocol, audits)
            path = OUT/'splits'/task/('outer_'+str(outer)+'.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                with np.load(path) as old:
                    np.testing.assert_array_equal(train, old['train']); np.testing.assert_array_equal(test, old['test'])
            else:
                np.savez_compressed(path, train=train, test=test)
            key = task+'/'+str(outer)
            configurations[key] = configuration
            splits[key] = {'path': str(path), 'sha256': base.sha(path), 'n_train': len(train), 'n_test': len(test),
                'train_rows_sha256': ahash(train), 'test_rows_sha256': ahash(test),
                'train_keys_sha256': khash(data.loc[train]), 'test_keys_sha256': khash(data.loc[test])}
            coverage[task].extend(test.tolist())
    np.testing.assert_array_equal(np.sort(coverage['historical']), np.flatnonzero(common))
    np.testing.assert_array_equal(np.sort(coverage['forward']), np.flatnonzero(common & data.custom_year.between(2018, 2024).to_numpy()))
    assert len(configurations) == 12
    reference_columns = base.KEYS+['custom_year', 'get_season', 'network_epoch', 'Regime_code', 'CPM', 'CO3', *GASES,
        'source_ozone_extreme_review', 'fixed_pollution_state', *['missing_'+f for f in GASES]]
    for name, reference in [('all_source_reference_rows.parquet', data[reference_columns]),
                            ('common_reference_rows.parquet', data.loc[common, reference_columns].reset_index(drop=True))]:
        path = OUT/name
        if path.exists():
            pd.testing.assert_frame_equal(reference, pd.read_parquet(path), check_exact=True)
        else:
            reference.to_parquet(path, index=False)
    if (OUT/'common_eligibility.npy').exists():
        np.testing.assert_array_equal(np.load(OUT/'common_eligibility.npy'), common)
    else:
        np.save(OUT/'common_eligibility.npy', common)
    data_reports(data, x, common)
    p = norm({'version': 'beijing-paired-chemistry-fixed-A-v5-20261118',
        'source_path': str(base.SOURCE), 'source_sha256': base.sha(base.SOURCE), 'source_rows': len(data),
        'source_keys_sha256': khash(data), 'common_PM_O3_rows': int(common.sum()), 'forward_OOF_rows': 82991,
        'common_keys_sha256': khash(data.loc[common]), 'common_eligibility_sha256': base.sha(OUT/'common_eligibility.npy'),
        'producer_sha256': base.sha(__file__), 'original_weather_features': original['features'],
        'original109_float32_matrix_sha256': ahash(x[original['features']].to_numpy(dtype=np.float32)),
        'full113_float32_matrix_sha256': ahash(x.to_numpy(dtype=np.float32)),
        'chemistry_float32_matrix_sha256': ahash(x[CHEMISTRY].to_numpy(dtype=np.float32)),
        'chemistry_source_alignment': 'Extra gas read of same immutable SOURCE, sorted stable Date/Site and exact key match; no positional assumption before validation',
        'source_extreme_flag': {'column': 'source_ozone_extreme_review',
            'values_sha256': ahash(pd.util.hash_pandas_object(data.source_ozone_extreme_review, index=False).to_numpy()),
            'policy': 'Preserved for metadata only, including flagged O3 observations; no deletion, predictor, cap or winsorization'},
        'units': {'CPM': 'ug/m3', 'CO3': 'ug/m3 MDA8', 'CCO': 'mg/m3', 'CNO2': 'ug/m3', 'CSO2': 'ug/m3'},
        'routes': ROUTES, 'settings': route_settings, 'splits': splits, 'locked_A_configurations': configurations,
        'candidate_catalog': 'None: no new candidates or hyperparameter/round search', 'planned_inner_fits': 0, 'planned_outer_fits': 48,
        'shared_population': 'ALL four routes train and test on identical original source-row keys with observed CPM and CO3; gas missingness never changes eligibility; every route including weather_common is genuinely refitted',
        'configuration_origin': 'Each outer fixed candidate/parameters/rounds was selected inside its original A outer training period using all observed PM, which may include training records lacking O3. That external fixed configuration is shared by all four new common-population routes; no new outer error is used for selection.',
        'missingness': 'CCO/CNO2/CSO2 NaN retained and handled by native XGBoost missing branches. No gas-complete filtering, global imputation or extra missingness predictors.',
        'feature_order': 'Original109 unchanged; with_O3 appends CO3; with_gases appends CCO,CNO2,CSO2; with_gases_O3 appends CO3,CCO,CNO2,CSO2',
        'training': 'Untransformed CPM reg:squarederror; all common training station-days weight1; exact frozen A parameters/seed20261116/rounds; cuda:0,nthread4,shared GPU lock',
        'prediction': 'Raw original-unit predictions retained, including all negative and zero values; no clipping or post-hoc calibration',
        'conditional_scope': 'Same-day co-pollutant conditional estimation, not pure-meteorological explained variance or a real-time future forecast. Differences quantify information-set routes under fixed external configuration, not an independently tuned effect and not an O3 causal effect.',
        'thresholds': {'PM_high': '>75 ug/m3 daily mean', 'O3_high': '>160 ug/m3 MDA8', 'states': STATES,
            'purpose': 'Fixed research descriptive states; no target threshold enters model fitting or candidate selection'},
        'prior_test_use': 'Finite exploratory follow-up motivated by previously inspected joint-high underprediction; reused outer periods are temporal benchmarks, not newly unseen holdouts.',
        'clustering': {'path': str(CLUSTERS), 'sha256': base.sha(CLUSTERS), 'n_regimes': 8,
            'policy': 'Original seasonal Kmeans unchanged; labels only descriptive evaluation groups, never predictors'},
        'evaluation_interface': {'report': 'evaluation/{forward,historical}/independent_evaluation_complete.json',
            'metrics': ['Pearson_r', 'R2', 'RMSE', 'MAE', 'bias', 'nonpositive_predictions'],
            'scopes': ['all', 'season', 'research_year', 'regime', 'pollution_state'],
            'cohorts': {'forward': ['paired_PM_O3_82991'], 'historical': ['paired_PM_O3_115891', 'paired_PM_O3_research_years2018_2024_82991']},
            'paired_contrasts': [['weather_common', 'with_O3'], ['weather_common', 'with_gases'], ['with_gases', 'with_gases_O3']],
            'uncertainty': '2000 fixed-prediction paired whole-date blocks,14-day primary7/28-day sensitivity; not model-refit or threshold bootstrap'},
        'registration_zero_fits': True, 'run_gate': 'Explicit --run --scheduled-by-parent and independently passed source/protocol/producer-matched preflight; root schedules actual48',
        'memory': {'root_pre_import_start_min_available_GiB': ROOT_START_MIN_GIB,
            'science_worker_pre_fit_min_available_GiB': WORKER_MIN_GIB,
            'actual_observations': 'Each fit records available RAM and process working-set/peak-working-set before waiting, before GPU lock, after prediction and after serialization; no fit is performed to gather registration observations'},
        'A_reports_sha256': {task: value['sha256'] for task, value in audits.items()},
        'reference_rows_sha256': {name: base.sha(OUT/name) for name in ['all_source_reference_rows.parquet', 'common_reference_rows.parquet']},
        'dependencies_sha256': {str(Path(m.__file__)): base.sha(m.__file__) for m in [base]},
        'runtime': {'python': sys.version.split()[0], 'xgboost': xgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}})
    p['signature'] = digest(p)
    path = OUT/'protocol.json'
    if path.exists():
        old = read(path)
        if old != p:
            assert refreeze and correction_note, 'Frozen paired chemistry protocol changed; explicit zero-fit correction is required'
            assert not list((OUT/'outer').rglob('complete.json')) and not list((OUT/'outer').rglob('model.ubj')), 'Cannot correct a protocol after any actual fit'
            archive = OUT/('protocol_before_zero_fit_correction_'+old['signature'][:12]+'.json')
            if archive.exists():
                assert read(archive) == old
            else:
                save(archive, old)
            registration = OUT/'registration_complete.json'
            if registration.exists():
                save(OUT/('registration_before_zero_fit_correction_'+old['signature'][:12]+'.json'), read(registration))
            save(OUT/('zero_fit_correction_'+p['signature'][:12]+'.json'), {'reason': correction_note,
                 'old_signature': old['signature'], 'new_signature': p['signature'], 'actual_fits_before_correction': 0,
                 'science_parameters_and_scoring_unchanged': True, 'time_utc': pd.Timestamp.now(tz='UTC').isoformat()})
            save(path, p)
    else:
        save(path, p)
    save(OUT/'registration_complete.json', {'status': 'registered_zero_fits', 'signature': p['signature'], 'source_rows': len(data),
         'common_PM_O3_rows': 115891, 'forward_OOF_rows': 82991, 'route_feature_counts': {r: len(s['features']) for r, s in route_settings.items()},
         'locked_A_outer_configurations': 12, 'planned_actual_outer_fits': 48, 'inner_fits': 0, 'actual_fits': 0, 'GPU_used': False})
    return p


def metrics(truth, prediction):
    result = base.metrics(truth, prediction)
    a, b = np.asarray(truth, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    ac, bc = a-a.mean(), b-b.mean()
    denominator = float(np.sqrt((ac@ac)*(bc@bc)))
    result['Pearson_r'] = float((ac@bc)/denominator) if denominator > 0 else None
    return result


def fit_outer(data, x, task, outer, route, p):
    key = task+'/'+str(outer)
    configuration = p['locked_A_configurations'][key]
    setting = p['settings'][route]
    features = setting['features']
    folder = OUT/'outer'/task/str(outer)/route
    folder.mkdir(parents=True, exist_ok=True)
    seal = folder/'complete.json'
    if seal.exists():
        old = read(seal)
        assert old['signature'] == p['signature'] and old['locked_A_configuration'] == configuration and old['features'] == features
        for name, value in old['files'].items():
            assert base.sha(folder/name) == value
        return old
    split = p['splits'][key]
    assert base.sha(split['path']) == split['sha256']
    with np.load(split['path']) as saved:
        train_rows, test_rows = saved['train'], saved['test']
    assert ahash(train_rows) == split['train_rows_sha256'] and ahash(test_rows) == split['test_rows_sha256']
    assert data.loc[np.r_[train_rows, test_rows], ['CPM', 'CO3']].notna().all().all()
    weights = np.ones(len(train_rows))
    assert ahash(weights) == configuration['common_training_weights_allones_sha256']
    params = configuration['parameters']
    ram = {'before_wait': memory_observation()}
    while available_gib() < WORKER_MIN_GIB:
        time.sleep(20)
    ram['before_gpu_lock'] = memory_observation()
    begun = time.perf_counter()
    with gpu_lock():
        train = xgb.DMatrix(x.loc[train_rows, features], label=data.loc[train_rows, 'CPM'], weight=weights, feature_names=features, nthread=4)
        model = xgb.train(params, train, num_boost_round=configuration['rounds'])
        test = xgb.DMatrix(x.loc[test_rows, features], feature_names=features, nthread=4)
        prediction = model.predict(test)
    ram['after_training_prediction'] = memory_observation()
    assert model.num_boosted_rounds() == configuration['rounds'] and np.isfinite(prediction).all()
    model.save_model(folder/'model.ubj')
    (folder/'native_config.json').write_text(model.save_config(), encoding='utf-8')
    np.save(folder/'train_weights.npy', weights)
    keep = base.KEYS+['custom_year', 'get_season', 'network_epoch', 'Regime_code', 'CPM', 'CO3', *GASES,
        'source_ozone_extreme_review', 'fixed_pollution_state', *['missing_'+f for f in GASES]]
    f = data.loc[test_rows, keep].copy().reset_index(drop=True)
    f['prediction'] = prediction
    f['task'] = task; f['outer_fold'] = outer; f['route'] = route; f['information_set'] = setting['information_set']
    f.to_parquet(folder/'predictions.parquet', index=False)
    save(folder/'selection.json', {'status': 'fixed_from_independently_passed_A', 'signature': p['signature'],
         'locked_A_configuration': configuration, 'new_inner_fits': 0, 'uses_new_outer_errors': False})
    ram['after_serialization'] = memory_observation()
    m = norm({'status': 'complete', 'signature': p['signature'], 'source_sha256': p['source_sha256'],
        'task': task, 'outer': int(outer), 'route': route, 'features': features, 'n_features': len(features), 'parameters': params,
        'rounds': configuration['rounds'], 'locked_A_configuration': configuration,
        'n_train': len(train_rows), 'n_test': len(test_rows), 'train_rows_sha256': ahash(train_rows), 'test_rows_sha256': ahash(test_rows),
        'train_keys_sha256': khash(data.loc[train_rows]), 'test_keys_sha256': khash(data.loc[test_rows]),
        'train_target_float32_sha256': ahash(data.loc[train_rows, 'CPM'].to_numpy(dtype=np.float32)), 'weights_sha256': ahash(weights),
        'training_feature_missing': {f: int(x.loc[train_rows, f].isna().sum()) for f in features},
        'test_feature_missing': {f: int(x.loc[test_rows, f].isna().sum()) for f in features},
        'seconds': time.perf_counter()-begun, 'RAM_observations': ram,
        'files': {name: base.sha(folder/name) for name in ['model.ubj', 'native_config.json', 'train_weights.npy', 'predictions.parquet', 'selection.json']}})
    save(seal, m)
    save(OUT/'progress.json', {'stage': 'outer', 'task': task, 'outer': outer, 'route': route,
         'rounds': configuration['rounds'], 'seconds': m['seconds'], 'updated_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    print('PAIRED_CHEMISTRY_OUTER', task, outer, route, len(test_rows), configuration['rounds'], flush=True)
    del train, test, model
    gc.collect()
    return m


def assemble(data, common, task, p):
    outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
    expected = data.loc[common & (data.custom_year.between(2018, 2024).to_numpy() if task == 'forward' else True)]
    frames, rows, state_rows = {}, [], []
    for route in ROUTES:
        parts = [pd.read_parquet(OUT/'outer'/task/str(outer)/route/'predictions.parquet') for outer in outer_ids]
        frame = pd.concat(parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert len(frame) == (82991 if task == 'forward' else 115891) and not frame.duplicated(base.KEYS).any()
        pd.testing.assert_frame_equal(expected[base.KEYS+['CPM', 'CO3']].reset_index(drop=True), frame[base.KEYS+['CPM', 'CO3']], check_exact=True)
        assert np.isfinite(frame.prediction).all()
        frame.to_parquet(OUT/(task+'_'+route+'_OOF.parquet'), index=False)
        frames[route] = frame
        cohorts = [('paired_PM_O3_82991' if task == 'forward' else 'paired_PM_O3_115891', frame)]
        if task == 'historical':
            cohorts.append(('paired_PM_O3_research_years2018_2024_82991', frame.loc[frame.custom_year.between(2018, 2024)]))
        for cohort, full in cohorts:
            scopes = [('all', 'all', full),
                *[('season', str(k), v) for k, v in full.groupby('get_season', observed=True)],
                *[('research_year', str(k), v) for k, v in full.groupby('custom_year', observed=True)],
                *[('regime', str(k), v) for k, v in full.groupby('Regime_code', observed=True)],
                *[('pollution_state', str(k), v) for k, v in full.groupby('fixed_pollution_state', observed=True)]]
            for scope, label, part in scopes:
                rows.append({'task': task, 'route': route, 'cohort': cohort, 'scope': scope, 'group': label,
                    'n_dates': int(part.Date.nunique()), **metrics(part.CPM, part.prediction)})
            for state in STATES:
                part = full.loc[full.fixed_pollution_state.eq(state)]
                state_rows.append({'task': task, 'route': route, 'cohort': cohort, 'state': state,
                    'n': len(part), 'n_dates': int(part.Date.nunique()), 'n_sites': int(part.Site.nunique()),
                    'fraction_rows': len(part)/len(full), 'observed_PM_mean': float(part.CPM.mean()) if len(part) else None,
                    'observed_O3_mean': float(part.CO3.mean()) if len(part) else None,
                    'predicted_PM_mean': float(part.prediction.mean()) if len(part) else None})
    paired = frames[ROUTES[0]][base.KEYS+['custom_year', 'get_season', 'Regime_code', 'CPM', 'CO3', 'fixed_pollution_state', 'outer_fold']].copy()
    for route, frame in frames.items():
        pd.testing.assert_frame_equal(frame[base.KEYS+['CPM', 'CO3']], frames[ROUTES[0]][base.KEYS+['CPM', 'CO3']], check_exact=True)
        paired['prediction_'+route] = frame.prediction.to_numpy()
    paired.to_parquet(OUT/(task+'_paired_predictions.parquet'), index=False)
    write_csv(pd.DataFrame(rows), OUT/(task+'_metrics.csv'))
    write_csv(pd.DataFrame(state_rows), OUT/(task+'_four_state_description.csv'))
    save(OUT/(task+'_training_complete.json'), {'status': 'complete', 'signature': p['signature'], 'task': task,
         'actual_outer_fits': len(outer_ids)*4, 'actual_inner_fits': 0, 'routes': ROUTES,
         'common_rows_per_route': len(expected), 'all_four_routes_same_training_and_test_keys': True,
         'OOF_sha256': {r: base.sha(OUT/(task+'_'+r+'_OOF.parquet')) for r in ROUTES},
         'paired_predictions_sha256': base.sha(OUT/(task+'_paired_predictions.parquet')),
         'metrics_sha256': base.sha(OUT/(task+'_metrics.csv')),
         'four_state_description_sha256': base.sha(OUT/(task+'_four_state_description.csv'))})


def run(data, x, common, p, tasks, preflight):
    q = read(preflight)
    assert q['status'] == 'passed' and q['protocol_signature'] == p['signature']
    assert q['protocol_sha256'] == base.sha(OUT/'protocol.json') and q['source_sha256'] == p['source_sha256']
    assert q['producer_sha256'] == p['producer_sha256'] == base.sha(__file__)
    save(OUT/'authorized_run_inputs.json', {'signature': p['signature'], 'preflight_path': str(preflight),
         'preflight_sha256': base.sha(preflight), 'parent_scheduling_explicit': True,
         'started_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    for task in tasks:
        for outer in (list(range(2018, 2025)) if task == 'forward' else list(range(5))):
            for route in ROUTES:
                fit_outer(data, x, task, outer, route, p)
        assemble(data, common, task, p)
    if all((OUT/(t+'_training_complete.json')).exists() for t in ['forward', 'historical']):
        seals = list((OUT/'outer').rglob('complete.json'))
        assert len(seals) == 48
        save(OUT/'training_complete.json', {'status': 'complete', 'signature': p['signature'],
             'actual_outer_fits': 48, 'actual_inner_fits': 0,
             'all_four_information_sets_actually_refitted_on_same_common_keys': True,
             'source_rows': 127225, 'historical_rows_per_route': 115891, 'forward_rows_per_route': 82991,
             'outer_seal_sha256': {str(path.resolve()): base.sha(path) for path in seals}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--scheduled-by-parent', action='store_true')
    parser.add_argument('--preflight', type=Path, default=OUT/'independent_preflight_audit.json')
    parser.add_argument('--tasks', nargs='+', choices=['forward', 'historical'], default=['forward', 'historical'])
    parser.add_argument('--refreeze-before-fits', action='store_true')
    parser.add_argument('--correction-note')
    args = parser.parse_args()
    assert not args.run or args.scheduled_by_parent, 'Root must explicitly schedule actual48 after independent preflight'
    assert not (args.run and args.refreeze_before_fits), 'Register zero-fit corrections separately from actual fits'
    data, x, original, common = prepare()
    p = freeze(data, x, original, common, args.refreeze_before_fits, args.correction_note)
    print('PAIRED_CHEMISTRY_REGISTERED_ZERO_FITS', p['signature'], flush=True)
    if args.run:
        run(data, x, common, p, args.tasks, args.preflight)


if __name__ == '__main__':
    main()
