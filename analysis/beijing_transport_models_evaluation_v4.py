"""Independent CPU replay and fixed-prediction evaluation of C transport models.

Never imports the C producer, fits a model, starts CUDA, or edits training
outputs. Default invocation only freezes the audit plan. --queue --wait is a
standard-library-only process until all actual C training and A/B review end.
"""
from pathlib import Path
import argparse
import ctypes
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/beijing_refinement_20261118/transport_models'
EVAL = OUT / 'evaluation'
ASSET_DIR = OUT.parent / 'transport_features'
PRODUCER = ROOT / 'analysis/beijing_transport_models_v4.py'
SOURCE = ROOT / 'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
CLUSTERS = ROOT / 'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
FIELDS = ROOT / 'analysis/beijing_preprocessing_protocol.json'
CI_SCRIPT = ROOT / 'analysis/beijing_optimization_evaluation_v2.py'
TRANSPORT = ['tr_u850_day_mean', 'tr_v850_day_mean', 'tr_omega850_day_mean',
    'tr_src_windcube_prev48', 'tr_src_t_td_prev48', 'tr_src_tp7_mm',
    'tr_src_u700_to_bj_prev48', 'tr_src_upomega700_prev48']
KEYS = ['source_row', 'Date', 'Site']
CPU_TOL = .005
CURVE_TOL = .005001
REPEATS = 2000
BLOCKS = [14, 7, 28]
DUST_EVENTS = {'published_2017_05_04_05': ['2017-05-04', '2017-05-05'],
    'diagnosed_2021_03_15': ['2021-03-15']}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.part')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def available_gib():
    if os.name != 'nt':
        return 100.
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
            *[(k, ctypes.c_ulonglong) for k in ['total', 'available', 'page', 'page_available',
                'virtual', 'virtual_available', 'extended']]]
    info = Memory(); info.length = ctypes.sizeof(info)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info))
    return info.available / 1024**3


def register():
    p = read(OUT / 'protocol.json')
    pre = read(OUT / 'independent_preflight_audit.json')
    asset_qa = read(ASSET_DIR / 'independent_asset_audit.json')
    assert pre['status'] == asset_qa['status'] == 'passed'
    assert pre['protocol_signature'] == p['signature']
    assert pre['protocol_sha256'] == sha(OUT / 'protocol.json')
    assert p['producer_sha256'] == pre['producer_sha256'] == sha(PRODUCER)
    assert p['source_sha256'] == pre['source_sha256'] == asset_qa['source_sha256']
    identity = {'protocol_signature': p['signature'], 'protocol_sha256': sha(OUT / 'protocol.json'),
        'producer_sha256': p['producer_sha256'], 'auditor_sha256': sha(__file__),
        'source_sha256': p['source_sha256'], 'asset_sha256': asset_qa['asset_sha256'],
        'asset_protocol_sha256': asset_qa['asset_protocol_sha256'],
        'independent_producer_gate_sha256': sha(OUT / 'independent_preflight_audit.json'),
        'independent_asset_gate_sha256': sha(ASSET_DIR / 'independent_asset_audit.json'),
        'independent_CI_implementation_sha256': sha(CI_SCRIPT),
        'no_GPU_no_model_training_no_C_producer_import': True,
        'inner_replay': 'Every sealed inner native model at its full validation set terminal round; all winning inner prefixes at their full validation sets. Reconstruct every candidate curve, shared-round choice and 1000/2000/4000 budget decision.',
        'outer_replay': 'Every row of every matched/nested native outer model and every original39 uniform reference model, explicitly CPU.',
        'raw_CPU_prediction_absolute_tolerance': CPU_TOL,
        'original_unit_curve_RMSE_absolute_tolerance': CURVE_TOL,
        'cohorts': {'forward': ['forward2018_2024'], 'historical': ['all_valid_source', 'common_research_years2018_2024']},
        'groups': ['all', 'season', 'research_year', 'fixed_original_Regime_code', 'training_only_Site_season_P75_high_state'],
        'high_error_supplement': 'Training-only Site/season P95 with training season fallback; no observation deletion.',
        'dust_events': DUST_EVENTS,
        'dust_purpose': 'Fixed diagnostic date groups, including previously inspected errors; no dust label enters any predictor, selection or filtering.',
        'date_block_CI': {'repeats': REPEATS, 'days': BLOCKS, 'reference': 'original39_uniform',
            'definition': 'Fixed OOF predictions, whole date blocks stratified by research year and season; all available cohort stations on a date remain together. Uncertainty of prediction-error difference, not model-refit uncertainty.'},
        'queue_gate': 'All24 actual C outer fits complete AND current training_process_exited.json successful marker; A/B scientific audit children exited with current protocol and both bound task-report/output hashes; RAM>=3.5GiB. Single sequential forward/historical science child.',
        'scheduler_revision': '20261118 root-authorized process-exit and current-report bindings; prior source/registration archived; scientific audit function unchanged.'}
    EVAL.mkdir(parents=True, exist_ok=True)
    path = EVAL / 'audit_registration.json'
    if path.exists():
        assert read(path)['identity'] == identity, 'Frozen C audit registration changed.'
    else:
        save(path, {'status': 'registered_before_CPU_audit', 'generated_utc': datetime.now(timezone.utc).isoformat(), 'identity': identity})
    return p


def verify_report(path, model_protocol, model_protocol_path, expected_task, auditor_sha256=None):
    """Standard-library validation of a completed task and its output bindings."""
    path = Path(path); report = read(path)
    assert report['status'] == 'passed' and report['task'] == expected_task
    assert report['signature'] == model_protocol['signature']
    assert report['protocol_sha256'] == sha(model_protocol_path)
    assert report['producer_sha256'] == model_protocol['producer_sha256']
    if auditor_sha256 is not None:
        assert report['auditor_sha256'] == auditor_sha256
    if 'source_sha256' in report:
        assert report['source_sha256'] == model_protocol['source_sha256']
    outputs = report['outputs_sha256']
    assert {'metrics_all_groups.csv', 'paired_gain_CI.csv'} <= set(outputs)
    for filename, expected in outputs.items():
        assert Path(filename).name == filename
        assert sha(path.parent / filename) == expected, 'Completed audit output changed: ' + filename
    return report


def queue(wait):
    p = register()
    gates = [OUT / 'training_complete.json', OUT / 'training_process_exited.json',
        OUT.parent / 'evaluation/complete.json']
    while not all(path.exists() for path in gates) or available_gib() < 3.5:
        if not wait:
            raise RuntimeError('C actual training and A/B independent review must finish before C evaluation.')
        print('C_EVALUATION_STDLIB_WAIT', [path.exists() for path in gates], round(available_gib(), 3), flush=True)
        time.sleep(30)
    training = read(gates[0]); exited = read(gates[1]); ab = read(gates[2])
    assert training['status'] == 'complete' and training['signature'] == p['signature'] and training['actual_outer_fits'] == 24
    assert len(list((OUT / 'outer').rglob('complete.json'))) == 24
    assert exited['status'] == 'exited_successfully' and exited['exit_code'] == 0
    assert exited['signature'] == p['signature']
    assert exited['protocol_sha256'] == sha(OUT / 'protocol.json')
    assert exited['producer_sha256'] == p['producer_sha256'] == sha(PRODUCER)
    assert exited['training_complete_sha256'] == sha(gates[0])
    assert exited['observed_exit_utc']
    assert ab['status'] == 'passed' and ab['sequential_children_exited'] is True
    ab_protocol_path = OUT.parent / 'protocol.json'; ab_protocol = read(ab_protocol_path)
    assert ab['signature'] == ab_protocol['signature']
    assert sha(ROOT / 'analysis/beijing_refinement_v4.py') == ab_protocol['producer_sha256']
    assert set(ab['task_reports']) == {'forward', 'historical'}
    for task in ['forward', 'historical']:
        path = OUT.parent / 'evaluation' / task / 'independent_evaluation_complete.json'
        assert sha(path) == ab['task_reports'][task]
        verify_report(path, ab_protocol, ab_protocol_path, task)
    for task in ['forward', 'historical']:
        complete = EVAL / task / 'independent_evaluation_complete.json'
        if complete.exists():
            verify_report(complete, p, OUT / 'protocol.json', task, sha(__file__))
            continue
        while available_gib() < 3.5:
            if not wait:
                raise RuntimeError('Insufficient free RAM for CPU evaluation.')
            print('C_EVALUATION_STDLIB_RAM_WAIT', task, round(available_gib(), 3), flush=True)
            time.sleep(30)
        log = EVAL / (task + '_independent_evaluation.log')
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run([sys.executable, '-X', 'utf8', '-u', str(Path(__file__).resolve()), '--task', task],
                cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        assert result.returncode == 0, (task, result.returncode, str(log))
        verify_report(complete, p, OUT / 'protocol.json', task, sha(__file__))
        print('C_EVALUATION_TASK_FINISHED', task, flush=True)
    save(EVAL / 'complete.json', {'status': 'passed', 'signature': p['signature'],
        'protocol_sha256': sha(OUT / 'protocol.json'), 'producer_sha256': p['producer_sha256'],
        'auditor_sha256': sha(__file__), 'sequential_children_exited': True,
        'no_GPU_no_model_fitting': True,
        'task_reports': {t: sha(EVAL / t / 'independent_evaluation_complete.json') for t in ['forward', 'historical']}})


def audit_task(task):
    # Import scientific packages only in the explicitly gated single-use child.
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
        os.environ.setdefault(name, '1')
    sys.path[:0] = [str(ROOT / 'analysis'), str(ROOT / '.analysis_libs'), str(ROOT / '.beijing_data_libs')]
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    import beijing_optimization_evaluation_v2 as CI
    p = register(); dest = EVAL / task; dest.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter(); bindings = {}; inner_metadata = {}; prefix_done = set()
    model_checks, baseline_checks, curve_checks, selection_checks, high_parts = [], [], [], [], []
    assert read(OUT / 'training_complete.json')['actual_outer_fits'] == 24
    training_gate = read(OUT / (task + '_training_complete.json'))
    assert training_gate['status'] == 'complete' and training_gate['signature'] == p['signature']
    assert sha(SOURCE) == p['source_sha256']
    for path, expected in p['dependencies_sha256'].items():
        assert sha(path) == expected

    def bind(path, expected=None):
        path = Path(path).resolve(); actual = sha(path)
        if expected is not None:
            assert actual == expected, 'Changed bound input: ' + str(path)
        bindings[str(path)] = actual
        return actual

    def ah(value):
        return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

    def kh(frame):
        return ah(pd.util.hash_pandas_object(frame[KEYS], index=False).to_numpy())

    def csv(frame, path):
        temp = path.with_suffix(path.suffix + '.part')
        frame.to_csv(temp, index=False, encoding='utf-8-sig', float_format='%.12g', date_format='%Y-%m-%d')
        temp.replace(path)

    # Independent source matrix reconstruction, without a producer import.
    fields = read(FIELDS)['non_site_weather_predictors']; assert len(fields) == 39
    needed = list(dict.fromkeys(['Date', 'Site', 'custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3', *fields]))
    data = pd.read_parquet(SOURCE, columns=needed).sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    data.Date = pd.to_datetime(data.Date).dt.as_unit('ns')
    data.insert(0, 'source_row', np.arange(len(data), dtype=np.int64))
    assert len(data) == 127225 and not data.duplicated(['Date', 'Site']).any()
    assert int(data.CPM.notna().sum()) == 118344
    site = pd.get_dummies(data.Site, prefix='site', dtype=np.float32); assert len(site.columns) == 70
    x = pd.concat([data[fields].astype(np.float32), site], axis=1); old_features = list(x.columns)
    assert p['original_design_matrix'] == {'shape': list(x.shape), 'columns': old_features,
        'dtype': 'float32', 'values_sha256': ah(x.to_numpy(dtype=np.float32))}
    pd.testing.assert_frame_equal(data[KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']],
        pd.read_parquet(OUT / 'reference_rows.parquet'), check_exact=True)
    bind(SOURCE, p['source_sha256']); bind(FIELDS); bind(OUT / 'reference_rows.parquet', p['reference_rows_sha256'])
    binding = read(OUT / 'asset_binding.json'); qa = read(ASSET_DIR / 'independent_asset_audit.json')
    assert binding['protocol_signature'] == p['signature'] and binding['asset_sha256'] == qa['asset_sha256']
    assert qa['status'] == 'passed' and qa['asset_protocol_sha256'] == p['transport_asset_protocol_file_sha256']
    asset = pd.read_parquet(ASSET_DIR / 'transport_features_all_source_rows.parquet')
    asset.Date = pd.to_datetime(asset.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[KEYS], asset[KEYS], check_exact=True)
    for field in TRANSPORT:
        x[field] = asset[field].astype(np.float32)
        assert not np.isinf(x[field]).any()
    features = list(x.columns)
    assert x.shape == (127225, 117) and features == p['new_feature_columns'] == binding['columns']
    assert ah(x.to_numpy(dtype=np.float32)) == binding['values_sha256']
    assert {f: int(x[f].isna().sum()) for f in TRANSPORT} == binding['missing_by_feature']
    matrix_saved = pd.read_parquet(OUT / 'design_matrix.parquet')
    pd.testing.assert_frame_equal(x, matrix_saved, check_exact=True)
    del matrix_saved, asset; gc.collect()
    for path, expected in [(ASSET_DIR / 'transport_features_all_source_rows.parquet', qa['asset_sha256']),
            (ASSET_DIR / 'protocol.json', qa['asset_protocol_sha256']),
            (OUT / 'protocol.json', None), (OUT / 'asset_binding.json', None),
            (OUT / 'design_matrix.parquet', None), (CLUSTERS, None)]:
        bind(path, expected)

    # Independent full-calendar split reconstruction, nearest-index gap checks.
    calendar = pd.date_range('2015-03-01', '2025-02-28'); assert len(calendar) == 3653
    month = (calendar.year.to_numpy() - 2015) * 12 + calendar.month.to_numpy() - 3
    research = calendar.year.to_numpy() - (calendar.month.to_numpy() < 3) - 2015
    source_day = ((data.Date - pd.Timestamp('2015-03-01')) / pd.Timedelta(days=1)).to_numpy(dtype=np.int64)
    valid = data.CPM.notna().to_numpy(); splits = {}
    def distance(mask):
        hits = np.flatnonzero(mask); assert len(hits)
        pos = np.arange(len(mask)); at = np.searchsorted(hits, pos)
        lo = np.where(at > 0, hits[np.maximum(at - 1, 0)], -1000000)
        hi = np.where(at < len(hits), hits[np.minimum(at, len(hits) - 1)], 1000000)
        return np.minimum(pos - lo, hi - pos)
    if task == 'forward':
        for kind, years in [('outer', range(2018, 2025)), ('inner', range(2016, 2024))]:
            for year in years:
                tr = valid & data.Date.lt(pd.Timestamp(year, 3, 1)).to_numpy()
                te = valid & data.Date.ge(pd.Timestamp(year, 3, 1)).to_numpy() & data.Date.lt(pd.Timestamp(year + 1, 3, 1)).to_numpy()
                splits[kind + '_' + str(year)] = (np.flatnonzero(tr), np.flatnonzero(te))
    else:
        for outer in range(5):
            test = month % 5 == outer; allowed = distance(test) > 14
            for inner in [None, 0, 1, 2]:
                te = test if inner is None else allowed & ((month + research) % 3 == inner)
                tr = allowed if inner is None else allowed & (distance(te) > 14)
                assert distance(te)[tr].min() >= 15
                name = 'outer_' + str(outer) + ('' if inner is None else '_inner_' + str(inner))
                splits[name] = (np.flatnonzero(valid & tr[source_day]), np.flatnonzero(valid & te[source_day]))
    def ids(name):
        a, b = splits[name]; frozen = p['splits'][task + '/' + name]
        indices_path = frozen['indices_path']; bind(indices_path, frozen['indices_sha256'])
        with np.load(indices_path) as z:
            np.testing.assert_array_equal(a, z['train']); np.testing.assert_array_equal(b, z['test'])
        assert frozen['n_train'] == len(a) and frozen['n_test'] == len(b)
        assert frozen['train_rows_sha256'] == ah(a) and frozen['test_rows_sha256'] == ah(b)
        assert frozen['train_keys_sha256'] == kh(data.loc[a]) and frozen['test_keys_sha256'] == kh(data.loc[b])
        bind(frozen['roles_path'], frozen['roles_sha256'])
        return a, b
    for name in splits:
        ids(name)

    pairs = [(d, c) for d in [2, 4, 6] for c in [12, 30]] if task == 'forward' else [(d, 30) for d in [2, 4, 6]]
    candidates = [{'id': f'D{d}_C{c}', 'depth': d, 'child': c, 'policy': 'uniform', 'order': i} for i, (d, c) in enumerate(pairs)]
    assert p['candidate_catalog'][task] == candidates
    def parameters(c):
        return {'objective': 'reg:squarederror', 'tree_method': 'hist', 'device': 'cuda:0', 'nthread': 4,
            'seed': 20261116, 'eta': .05, 'lambda': 5., 'max_bin': 256, 'subsample': .85,
            'colsample_bytree': .9, 'max_depth': c['depth'], 'min_child_weight': c['child'], 'disable_default_eval_metric': 1}
    assert p['parameters_by_task_candidate'][task] == {c['id']: parameters(c) for c in candidates}
    def cpu_model(path, columns, rounds):
        model = xgb.Booster(); model.load_model(path)
        model.set_param({'device': 'cpu', 'nthread': 2})
        assert model.feature_names == columns and model.num_features() == len(columns) and model.num_boosted_rounds() == rounds
        return model
    def predict(model, b, columns, rounds=None):
        dm = xgb.DMatrix(x.loc[b, columns], feature_names=columns, nthread=2)
        kwargs = {} if rounds is None else {'iteration_range': (0, int(rounds))}
        return model.predict(dm, **kwargs).astype(np.float64)
    def inner_name(outer, inner):
        return 'inner_' + str(inner) if task == 'forward' else f'outer_{outer}_inner_{inner}'
    def load_inner(name, c, budget):
        key = (name, c['id'], budget)
        if key in inner_metadata:
            return inner_metadata[key]
        folder = OUT / 'inner' / task / name / c['id'] / ('b' + str(budget))
        seal = read(folder / 'complete.json'); a, b = ids(name)
        assert seal['signature'] == p['signature'] and seal['asset_binding_signature'] == binding['signature']
        assert seal['task'] == task and seal['split_name'] == name and seal['candidate'] == c and seal['budget'] == budget
        assert seal['parameters'] == parameters(c) and seal['features'] == features
        assert seal['n_train'] == len(a) and seal['n_validation'] == len(b)
        assert seal['train_rows_sha256'] == ah(a) and seal['validation_rows_sha256'] == ah(b)
        assert seal['train_keys_sha256'] == kh(data.loc[a]) and seal['validation_keys_sha256'] == kh(data.loc[b])
        assert seal['train_target_float32_sha256'] == ah(data.loc[a, 'CPM'].to_numpy(dtype=np.float32))
        assert seal['weights_sha256'] == ah(np.ones(len(a))) and seal['source_sha256'] == p['source_sha256']
        for f, h in seal['files'].items():
            bind(folder / f, h)
        bind(folder / 'complete.json')
        curve = np.load(folder / 'curves.npz')['RMSE']
        assert curve.shape == (budget,) and np.isfinite(curve).all()
        model = cpu_model(folder / 'model.ubj', features, budget)
        y = data.loc[b, 'CPM'].to_numpy(dtype=np.float64)
        recovered = predict(model, b, features)
        rmse = float(np.sqrt(np.mean((recovered - y)**2)))
        assert abs(rmse - float(curve[-1])) < CURVE_TOL, (folder, rmse, curve[-1])
        curve_checks.append({'split': name, 'candidate': c['id'], 'budget': budget, 'round': budget,
            'n_validation': len(b), 'kind': 'full_validation_terminal_CPU',
            'stored_original_RMSE': float(curve[-1]), 'CPU_original_RMSE': rmse,
            'absolute_error': abs(rmse - float(curve[-1]))})
        inner_metadata[key] = (folder, curve)
        del model, recovered; gc.collect()
        print('C_CPU_INNER_PASSED', task, name, c['id'], budget, flush=True)
        return folder, curve
    def replay_prefix(name, c, budget, rounds):
        key = (name, c['id'], budget, rounds)
        if key in prefix_done:
            return
        prefix_done.add(key); folder, curve = load_inner(name, c, budget)
        if rounds == budget:
            return
        _, b = ids(name); model = cpu_model(folder / 'model.ubj', features, budget)
        pred = predict(model, b, features, rounds)
        rmse = float(np.sqrt(np.mean((pred - data.loc[b, 'CPM'].to_numpy(dtype=float))**2)))
        assert abs(rmse - float(curve[rounds - 1])) < CURVE_TOL
        curve_checks.append({'split': name, 'candidate': c['id'], 'budget': budget, 'round': rounds,
            'n_validation': len(b), 'kind': 'winning_prefix_full_validation_CPU',
            'stored_original_RMSE': float(curve[rounds - 1]), 'CPU_original_RMSE': rmse,
            'absolute_error': abs(rmse - float(curve[rounds - 1]))})
        del model, pred; gc.collect()
    def selection(outer):
        inners = [outer - 2, outer - 1] if task == 'forward' else [0, 1, 2]
        budget = 1000
        while True:
            rows, means, sources = [], [], []
            for c in candidates:
                curves = []
                for inner in inners:
                    name = inner_name(outer, inner); folder, curve = load_inner(name, c, budget)
                    curves.append(curve)
                    sources.append({'candidate': c['id'], 'inner': inner, 'path': str(folder / 'curves.npz'),
                        'sha256': sha(folder / 'curves.npz'), 'seal_sha256': sha(folder / 'complete.json')})
                mean = np.mean(np.stack(curves), axis=0); means.append(mean); j = int(np.argmin(mean))
                rows.append({'candidate': c, 'rounds': j + 1, 'score': float(mean[j]), 'budget': budget,
                    'contributors_per_round': len(inners), 'inner_scores': [float(v[j]) for v in curves]})
            rows.sort(key=lambda z: (z['score'], z['candidate']['order'], z['rounds']))
            edge = rows[0]['rounds'] >= budget - 50
            selection_checks.append({'outer': outer, 'budget': budget, 'candidates': len(candidates),
                'inner_contributors_per_round': len(inners), 'winner_id': rows[0]['candidate']['id'],
                'winner_round': rows[0]['rounds'], 'extended': bool(edge and budget < 4000), 'uses_outer_errors': False})
            if not edge or budget == 4000:
                break
            budget *= 2
        folder = OUT / 'selection' / task / str(outer)
        with np.load(folder / 'mean_curves.npz') as z:
            np.testing.assert_array_equal(z['RMSE'], np.stack(means))
            np.testing.assert_array_equal(z['candidate_ids'], [c['id'] for c in candidates])
            np.testing.assert_array_equal(z['contributors'], np.full(budget, len(inners), dtype=np.int16))
        meta = {'signature': p['signature'], 'asset_binding_signature': binding['signature'],
            'task': task, 'outer': outer, 'choice': rows[0], 'candidates': rows, 'budget': budget,
            'inner_ids': inners, 'sources': sources, 'uses_outer_errors': False,
            'mean_curves_sha256': sha(folder / 'mean_curves.npz')}
        assert read(folder / 'selection.json') == meta
        bind(folder / 'selection.json'); bind(folder / 'mean_curves.npz')
        for inner in inners:
            replay_prefix(inner_name(outer, inner), rows[0]['candidate'], budget, rows[0]['rounds'])
        return rows[0], meta

    outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
    parts = {'matched': [], 'nested': [], 'original39_uniform': []}
    needed_prediction = KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'prediction', 'outer_fold', 'route', 'task', 'information_set']
    for outer in outer_ids:
        a, b = ids('outer_' + str(outer)); ref = p['baseline_references'][task + '/' + str(outer)]
        assert ref['features'] == old_features and ref['seed'] == 20261116
        assert ref['n_train'] == len(a) and ref['n_test'] == len(b)
        assert ref['train_rows_sha256'] == ah(a) and ref['test_rows_sha256'] == ah(b)
        for entry in ref['files'].values():
            bind(entry['path'], entry['sha256'])
        old_seal = read(ref['files']['complete']['path']); old_choice = ref['choice']
        assert old_seal['choice'] == old_choice and old_seal['parameters'] == ref['parameters']
        old_selection = read(ref['files']['selection']['path'])
        assert (old_selection['choices']['uniform'] if task == 'forward' else old_selection['choice']) == old_choice
        assert old_choice['policy'] == 'uniform' and old_seal['n_train'] == len(a) and old_seal['n_test'] == len(b)
        np.testing.assert_array_equal(np.load(ref['files']['train_weights']['path']), np.ones(len(a)))
        f = pd.read_parquet(ref['files']['prediction']['path']); f.Date = pd.to_datetime(f.Date).dt.as_unit('ns')
        pd.testing.assert_frame_equal(data.loc[b, KEYS + ['CPM']].reset_index(drop=True), f[KEYS + ['CPM']], check_exact=True)
        if task == 'forward':
            old_roles = pd.read_parquet(ref['files']['split_rows']['path'])
            pd.testing.assert_frame_equal(data.loc[a, KEYS].reset_index(drop=True),
                old_roles.loc[old_roles.role.eq('train'), KEYS].reset_index(drop=True), check_exact=True)
        model = cpu_model(ref['files']['model']['path'], old_features, old_choice['rounds'])
        pred = predict(model, b, old_features)
        error = float(np.max(np.abs(pred - f.prediction.to_numpy(dtype=float))))
        assert error < CPU_TOL
        baseline_checks.append({'task': task, 'outer': outer, 'route': 'original39_uniform', 'rounds': old_choice['rounds'],
            'n_train': len(a), 'n_test': len(b), 'all_test_rows_CPU_replayed': len(b),
            'max_CPU_prediction_error': error, 'status': 'passed'})
        f['outer_fold'] = outer; f['route'] = 'original39_uniform'; f['task'] = task
        f['information_set'] = 'original39_plus70_site_109'; parts['original39_uniform'].append(f[needed_prediction])
        del model, pred

        nested, nested_meta = selection(outer)
        for route in ['matched', 'nested']:
            folder = OUT / 'outer' / task / str(outer) / route; seal = read(folder / 'complete.json')
            if route == 'matched':
                c = old_choice
                choice = {'candidate': {k: c[k] for k in ['id', 'depth', 'child', 'policy', 'order']},
                    'rounds': int(c['rounds']), 'archived_budget': int(c['budget']), 'selection_origin': 'archived_original39_uniform'}
                meta = {'protocol_signature': p['signature'], 'uses_new_outer_errors': False,
                    'selection_origin': 'archived_original39_uniform', 'baseline_reference': ref}
                params = ref['parameters']
            else:
                choice, meta, params = nested, nested_meta, parameters(nested['candidate'])
            assert seal['status'] == 'complete' and seal['signature'] == p['signature']
            assert seal['asset_binding_signature'] == binding['signature'] and seal['asset_sha256'] == binding['asset_sha256']
            assert seal['choice'] == choice and seal['selection_metadata'] == meta and read(folder / 'selection.json') == meta
            assert seal['parameters'] == params and seal['features'] == features
            assert seal['baseline_reference'] == ref and seal['source_sha256'] == p['source_sha256']
            assert seal['n_train'] == len(a) and seal['n_test'] == len(b)
            assert seal['train_rows_sha256'] == ah(a) and seal['test_rows_sha256'] == ah(b)
            assert seal['train_keys_sha256'] == kh(data.loc[a]) and seal['test_keys_sha256'] == kh(data.loc[b])
            assert seal['train_target_float32_sha256'] == ah(data.loc[a, 'CPM'].to_numpy(dtype=np.float32))
            for filename, expected in seal['files'].items():
                bind(folder / filename, expected)
            bind(folder / 'complete.json')
            np.testing.assert_array_equal(np.load(folder / 'train_weights.npy'), np.ones(len(a)))
            f = pd.read_parquet(folder / 'predictions.parquet'); f.Date = pd.to_datetime(f.Date).dt.as_unit('ns')
            pd.testing.assert_frame_equal(data.loc[b, KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']].reset_index(drop=True),
                f[KEYS + ['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']], check_exact=True)
            assert f.outer_fold.eq(outer).all() and f.route.eq(route).all() and f.task.eq(task).all()
            assert f.information_set.eq(p['new_information_set']).all()
            model = cpu_model(folder / 'model.ubj', features, choice['rounds']); pred = predict(model, b, features)
            error = float(np.max(np.abs(pred - f.prediction.to_numpy(dtype=float))))
            assert error < CPU_TOL, (folder, error)
            model_checks.append({'task': task, 'outer': outer, 'route': route, 'rounds': choice['rounds'],
                'n_train': len(a), 'n_test': len(b), 'all_test_rows_CPU_replayed': len(b),
                'max_CPU_prediction_error': error, 'information_set': p['new_information_set'], 'status': 'passed'})
            parts[route].append(f[needed_prediction])
            del model, pred; gc.collect()
            print('C_CPU_OUTER_PASSED', task, outer, route, len(b), error, flush=True)
        # Both high-value thresholds use this outer training set only.
        train = data.loc[a]; held = data.loc[b, KEYS + ['get_season', 'CPM']].copy()
        for q, label in [(.75, 'P75'), (.95, 'P95')]:
            cut = train.groupby(['Site', 'get_season'], observed=True).CPM.quantile(q)
            fallback = train.groupby('get_season', observed=True).CPM.quantile(q)
            values = cut.reindex(pd.MultiIndex.from_frame(held[['Site', 'get_season']])).to_numpy(dtype=float, copy=True)
            missing = ~np.isfinite(values)
            values[missing] = held.get_season.map(fallback).to_numpy(dtype=float)[missing]
            assert np.isfinite(values).all()
            held['threshold_training_' + label] = values
            held['high_training_' + label] = held.CPM.to_numpy() > values
        held['outer_fold'] = outer
        high_parts.append(held[KEYS + ['outer_fold', 'threshold_training_P75', 'threshold_training_P95', 'high_training_P75', 'high_training_P95']])

    # Also replay every initial/extended cached model, even if not a final winner.
    for path in sorted((OUT / 'inner' / task).rglob('complete.json')):
        seal = read(path)
        assert seal['candidate'] in candidates
        load_inner(seal['split_name'], seal['candidate'], seal['budget'])
    expected = 84367 if task == 'forward' else 118344
    eligible = data.CPM.notna() & (data.custom_year.between(2018, 2024) if task == 'forward' else True)
    frames = {}
    for route, list_parts in parts.items():
        f = pd.concat(list_parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert len(f) == expected and not f.duplicated(KEYS).any()
        pd.testing.assert_frame_equal(data.loc[eligible, KEYS + ['CPM']].reset_index(drop=True), f[KEYS + ['CPM']], check_exact=True)
        path = OUT / (task + '_' + route + '_OOF.parquet')
        bind(path, training_gate['OOF_sha256'][route])
        stored = pd.read_parquet(path); stored.Date = pd.to_datetime(stored.Date).dt.as_unit('ns')
        pd.testing.assert_frame_equal(f, stored[needed_prediction], check_exact=True)
        frames[route] = f
    paired_path = OUT / (task + '_paired_predictions.parquet')
    bind(paired_path, training_gate['paired_predictions_sha256'])
    stored = pd.read_parquet(paired_path)
    pd.testing.assert_frame_equal(frames['matched'][KEYS + ['CPM']], stored[KEYS + ['CPM']], check_exact=True)
    for route, f in frames.items():
        np.testing.assert_array_equal(stored['prediction_' + route], f.prediction)
    high = pd.concat(high_parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
    high.to_parquet(dest / 'training_only_high_thresholds.parquet', index=False)
    labels = pd.read_parquet(CLUSTERS, columns=['Date', 'Site', 'Regime_code'])
    labels.Date = pd.to_datetime(labels.Date).dt.as_unit('ns')
    assert not labels.duplicated(['Date', 'Site']).any()
    for route, f in list(frames.items()):
        f = f.merge(labels, on=['Date', 'Site'], how='left', validate='one_to_one')
        f = f.merge(high.drop(columns='outer_fold'), on=KEYS, how='left', validate='one_to_one')
        assert f.Regime_code.notna().all() and f.high_training_P75.notna().all()
        frames[route] = f

    def metrics(y, pred):
        y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
        assert len(y) and np.isfinite(y).all() and np.isfinite(pred).all()
        err = pred - y; yc = y - y.mean(); pc = pred - pred.mean()
        sums = float(yc @ yc); den = float(np.sqrt(sums * (pc @ pc)))
        return {'n': len(y), 'RMSE': float(np.sqrt(np.mean(err**2))), 'MAE': float(np.mean(abs(err))),
            'R2': float(1 - (err @ err) / sums) if sums > 0 else None,
            'Pearson_r': float((yc @ pc) / den) if den > 0 else None,
            'bias': float(err.mean()), 'nonpositive_predictions': int((pred <= 0).sum())}
    def groups(f):
        yield 'all', 'all', f
        for scope, col in [('season', 'get_season'), ('research_year', 'custom_year'), ('regime', 'Regime_code'), ('high_state', 'high_training_P75')]:
            for group, g in f.groupby(col, observed=True, sort=True):
                yield scope, str(group), g
    def cohorts(f):
        yield ('forward2018_2024' if task == 'forward' else 'all_valid_source'), f
        if task == 'historical':
            yield 'common_research_years2018_2024', f.loc[f.custom_year.between(2018, 2024)]
    table, intervals, paired_checks, dust, daily, high_errors = [], [], [], [], [], []
    CI.REPEATS = REPEATS
    for route, f in frames.items():
        for cohort, z in cohorts(f):
            for scope, group, part in groups(z):
                table.append({'task': task, 'route': route, 'cohort': cohort, 'scope': scope, 'group': group,
                    'n_dates': int(part.Date.nunique()), **metrics(part.CPM, part.prediction)})
            for threshold in ['P75', 'P95']:
                for high_flag, part in z.groupby('high_training_' + threshold, observed=True):
                    high_errors.append({'task': task, 'route': route, 'cohort': cohort,
                        'training_threshold': threshold, 'high_state': str(high_flag), 'n_dates': int(part.Date.nunique()),
                        'mean_observed': float(part.CPM.mean()), 'mean_predicted': float(part.prediction.mean()),
                        **metrics(part.CPM, part.prediction)})
        full_sse = float(np.sum((f.prediction - f.CPM)**2))
        for date, part in f.groupby('Date', sort=True):
            values = {'task': task, 'route': route, 'date': date.strftime('%Y-%m-%d'),
                'n_sites': int(part.Site.nunique()), 'mean_observed': float(part.CPM.mean()),
                'mean_predicted': float(part.prediction.mean()), 'max_observed': float(part.CPM.max()),
                'SSE_fraction_of_all_route_errors': float(np.sum((part.prediction - part.CPM)**2) / full_sse),
                **metrics(part.CPM, part.prediction)}
            daily.append(values)
        for event, dates in DUST_EVENTS.items():
            part = f.loc[f.Date.isin(pd.to_datetime(dates))]
            if not len(part):
                dust.append({'task': task, 'route': route, 'event': event, 'dates': '|'.join(dates),
                    'status': 'outside_evaluated_date_cohort', 'n': 0})
                continue
            dust.append({'task': task, 'route': route, 'event': event, 'dates': '|'.join(dates), 'status': 'scored_in_main_cohort',
                'n_dates': int(part.Date.nunique()), 'mean_observed': float(part.CPM.mean()), 'mean_predicted': float(part.prediction.mean()),
                'SSE_fraction_of_all_route_errors': float(np.sum((part.prediction - part.CPM)**2) / full_sse),
                **metrics(part.CPM, part.prediction)})
    for route in ['matched', 'nested']:
        f = frames[route].rename(columns={'prediction': 'new'}).merge(
            frames['original39_uniform'][KEYS + ['CPM', 'prediction']].rename(columns={'CPM': 'reference_truth', 'prediction': 'reference'}),
            on=KEYS, validate='one_to_one')
        assert len(f) == expected
        np.testing.assert_array_equal(f.CPM, f.reference_truth)
        paired_checks.append({'task': task, 'route': route, 'reference': 'original39_uniform', 'n': len(f),
            'n_dates': int(f.Date.nunique()), 'same_source_keys': True, 'same_truth': True})
        for cohort, z in cohorts(f):
            for scope, group, part in groups(z):
                for days in BLOCKS:
                    result = CI.paired_ci(part.reset_index(drop=True), 'CPM', days)
                    intervals.append({'task': task, 'route': route, 'reference': 'original39_uniform',
                        'cohort': cohort, 'scope': scope, 'group': group, **result})
            print('C_PAIRED_DATE_BLOCK_CI_FINISHED', task, route, cohort, flush=True)
        CI.WEIGHT_CACHE.clear(); gc.collect()
    outputs = [('metrics_all_groups.csv', table), ('paired_gain_CI.csv', intervals), ('paired_key_audit.csv', paired_checks),
        ('native_outer_model_audit.csv', model_checks), ('original39_native_CPU_audit.csv', baseline_checks),
        ('inner_curve_CPU_replays.csv', curve_checks), ('selection_and_budget_audit.csv', selection_checks),
        ('dust_event_errors.csv', dust), ('daily_error_diagnostics.csv', daily), ('high_value_errors.csv', high_errors)]
    for name, rows in outputs:
        csv(pd.DataFrame(rows), dest / name)
    # Cross-check producer metrics separately; independent metrics above remain authoritative.
    producer_metrics = pd.read_csv(OUT / (task + '_metrics.csv'))
    for route, f in frames.items():
        row = producer_metrics.loc[producer_metrics.route.eq(route) & producer_metrics.scope.eq('all_eligible')].iloc[0]
        own = metrics(f.CPM, f.prediction)
        for field in ['RMSE', 'MAE', 'R2', 'Pearson_r', 'bias']:
            assert abs(float(row[field]) - own[field]) < 1e-8, (route, field, row[field], own[field])
    bind(OUT / (task + '_metrics.csv'), training_gate['metrics_sha256'])
    expected_new_models = 14 if task == 'forward' else 10
    assert len(model_checks) == expected_new_models
    assert len(inner_metadata) == len(list((OUT / 'inner' / task).rglob('complete.json')))
    report = {'status': 'passed', 'task': task, 'signature': p['signature'],
        'protocol_sha256': sha(OUT / 'protocol.json'), 'producer_sha256': p['producer_sha256'],
        'source_sha256': p['source_sha256'], 'auditor_sha256': sha(__file__),
        'asset_binding_signature': binding['signature'], 'asset_sha256': binding['asset_sha256'],
        'audit_registration_sha256': sha(EVAL / 'audit_registration.json'),
        'preflight_sha256': sha(OUT / 'independent_preflight_audit.json'),
        'asset_independent_QA_sha256': sha(ASSET_DIR / 'independent_asset_audit.json'),
        'no_GPU_no_model_fitting_no_C_producer_import': True, 'native_new_outer_models': len(model_checks),
        'outer_native_CPU_rows': sum(v['all_test_rows_CPU_replayed'] for v in model_checks),
        'max_CPU_saved_outer_prediction_error': max(v['max_CPU_prediction_error'] for v in model_checks),
        'native_original39_reference_models': len(baseline_checks),
        'sealed_inner_models_and_curves': len(inner_metadata), 'inner_original_unit_curve_CPU_replays': len(curve_checks),
        'max_inner_original_unit_curve_RMSE_error': max(v['absolute_error'] for v in curve_checks),
        'selection_and_common_budget_reconstructed_without_outer_errors': True,
        'original_station_day_keys_and_all_raw_negative_predictions_scored': True,
        'training_only_P75_P95_thresholds': True, 'fixed_original_Kmeans_regime_groups': True,
        'dust_events_diagnostic_only_no_label_predictor_or_deletion': True,
        'Pearson_r_reported_separately_from_R2': True, 'metric_rows': len(table),
        'paired_interval_rows': len(intervals), 'date_block_repeats': REPEATS, 'date_block_lengths': BLOCKS,
        'predictor_inputs_and_prediction_bindings': bindings,
        'outputs_sha256': {path.name: sha(path) for path in dest.iterdir() if path.suffix in ['.csv', '.parquet']},
        'seconds': time.perf_counter() - started}
    save(dest / 'independent_evaluation_complete.json', report)
    overall = [row for row in table if row['scope'] == 'all']
    print('C_INDEPENDENT_EVALUATION_PASSED', task, json.dumps(overall, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--queue', action='store_true')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--task', choices=['forward', 'historical'])
    args = parser.parse_args()
    assert not (args.queue and args.task)
    if args.task:
        audit_task(args.task)
    elif args.queue:
        queue(args.wait)
    else:
        p = register()
        print('C_CPU_AUDIT_REGISTERED_NO_SCIENCE_IMPORT_NO_FIT', p['signature'], flush=True)
