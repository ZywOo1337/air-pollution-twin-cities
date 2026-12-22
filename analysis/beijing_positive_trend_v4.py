"""Finite positive-log-link trend + additive residual XGBoost experiment.

Default invocation registers a data-checked protocol, with ZERO baseline/tree
fits. Explicit parent scheduling and independent preflight are required to run.
All earlier producers, original records, splits and K-means labels are read-only.
"""
from __future__ import annotations
import os
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_key, '2')
from pathlib import Path
import sys, json, hashlib, argparse, gc, time, warnings, ctypes
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
import beijing_model_training as base
import beijing_blocked_interpolation_v3 as blocked
from beijing_explanations import gpu_lock
import numpy as np
import pandas as pd
import xgboost as xgb
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
import joblib

OUT = ROOT/'outputs/beijing_refinement_20261118/positive_trend_models'
AB = ROOT/'outputs/beijing_refinement_20261118'
SEED = 20261116
FAMILY = 'positive_trend_XGB'
ALPHAS = [.0001, .001, .01]
POISSON_SETTINGS = {'solver': 'newton-cholesky', 'max_iter': 300, 'tol': 1e-8,
                    'fit_intercept': True, 'warm_start': False}
GRADIENT_TOL = 1e-6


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
    frame.to_csv(path, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', float_format='%.12g')


def available_gib():
    if os.name != 'nt':
        return 100.
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong),
                    *[(n, ctypes.c_ulonglong) for n in ['total', 'available', 'page', 'page_available',
                                                       'virtual', 'virtual_available', 'extended']]]
    status = Memory()
    status.length = ctypes.sizeof(status)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available/1024**3


def prepare():
    data, x, settings = base.prepare()
    setting = deepcopy(next(s for s in settings if s['target'] == 'CPM' and s['spec'] == 'weather'))
    x = x[setting['features']].copy()
    setting['baseline_features'] = setting['trend_features'].copy()
    setting['residual_features'] = [f for f in setting['features'] if f != 'elapsed_years']
    assert x.shape == (127225, 109) and len(setting['baseline_features']) == 80
    assert len(setting['residual_features']) == 108 and np.isfinite(x.to_numpy()).all()
    assert 'elapsed_years' in setting['baseline_features']
    assert not any(f.startswith('tr_') for f in x)
    assert all(f in setting['residual_features'] for f in ['doy_sin', 'doy_cos', 'doy2_sin', 'doy2_cos'])
    assert all(f in setting['residual_features'] for f in setting['groups']['站点'])
    observed = data.CPM.dropna().to_numpy(dtype=np.float64)
    domain = {'n_source_rows': len(data), 'n_observed': len(observed), 'n_missing': int(data.CPM.isna().sum()),
              'n_negative': int((observed < 0).sum()), 'n_zero': int((observed == 0).sum()),
              'min': float(observed.min()), 'max': float(observed.max()),
              'all_observed_finite': bool(np.isfinite(observed).all()),
              'zero_and_nonnegative_continuous_in_loss_domain': bool(PoissonRegressor()._get_loss().in_y_true_range(np.array([0., .25, 1.]))),
              'negative_in_loss_domain': bool(PoissonRegressor()._get_loss().in_y_true_range(np.array([-.01, 1.]))),
              'no_fit_for_domain_check': True}
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT/'target_domain_check.json', domain)
    assert domain['all_observed_finite'] and domain['n_negative'] == 0, 'Negative/nonfinite observed targets: report only; do not delete or alter observations'
    assert len(observed) == 118344 and domain['zero_and_nonnegative_continuous_in_loss_domain'] and not domain['negative_in_loss_domain']
    calendar = blocked.make_calendar()
    indices = (data.Date-blocked.START).dt.days.to_numpy(dtype=np.int64)
    assert np.array_equal(calendar.Date.to_numpy()[indices], data.Date.to_numpy())
    return data, x, setting, calendar, indices, domain


def catalog():
    result = []
    for alpha in ALPHAS:
        for depth in [4, 6]:
            result.append({'id': 'P_A'+str(alpha).replace('.', 'p')+'_D'+str(depth)+'_C30',
                           'family': FAMILY, 'alpha': alpha, 'depth': depth, 'child': 30, 'order': len(result)})
    assert len(result) == 6
    return result


def parameters(candidate):
    result = base.params(candidate, 4)
    result.update(device='cuda:0', seed=SEED, grow_policy='depthwise')
    return result


def split_name(task, outer, inner=None):
    if task == 'forward':
        return 'outer_'+str(outer) if inner is None else 'inner_'+str(inner)
    return 'outer_'+str(outer)+('' if inner is None else '_inner_'+str(inner))


def split(data, calendar, indices, task, outer, inner=None):
    valid = data.CPM.notna().to_numpy()
    if task == 'forward':
        year = int(outer if inner is None else inner)
        start, stop = base.period(year)
        train = valid & data.Date.lt(start).to_numpy()
        test = valid & data.Date.ge(start).to_numpy() & data.Date.lt(stop).to_numpy()
        assert data.loc[train, 'Date'].max() < data.loc[test, 'Date'].min()
    else:
        masks = blocked.calendar_masks(calendar, int(outer), None if inner is None else int(inner))
        train = valid & masks['train'][indices]
        test = valid & masks['test' if inner is None else 'validation'][indices]
        test_dates = np.zeros(len(calendar), dtype=bool)
        test_dates[np.unique(indices[test])] = True
        assert blocked.nearest_distance(test_dates)[np.unique(indices[train])].min() >= 15
    a, b = np.flatnonzero(train), np.flatnonzero(test)
    assert len(a) > 1000 and len(b) > 1000 and not np.intersect1d(a, b).size
    return a, b


def reference(task, outer, data, train, test):
    old = ROOT/'outputs/beijing_optimization_20261117'
    if task == 'forward':
        directory = old/'modeling/outer'/str(outer)/'CPM__weather__shared39'
        selection_path = directory/'selection.json'
        choice = read(selection_path)['choices']['uniform']
        directory = directory/'models'/(choice['id']+'_r'+str(choice['rounds'])+'_s'+str(SEED))
    else:
        directory = old/'blocked_interpolation/outer'/str(outer)/'CPM__weather__shared39'
        selection_path = directory/'selection.json'
        choice = read(selection_path)['choice']
    metadata = read(directory/'complete.json')
    assert metadata['choice'] == choice and choice['policy'] == 'uniform'
    assert metadata['n_train'] == len(train) and metadata['n_test'] == len(test)
    path = directory/'predictions.parquet'
    assert base.sha(path) == metadata['files']['predictions.parquet']
    f = pd.read_parquet(path, columns=base.KEYS+['CPM'])
    f.Date = pd.to_datetime(f.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data.loc[test, base.KEYS+['CPM']].reset_index(drop=True), f, check_exact=True)
    return {'task': task, 'outer': int(outer), 'route': 'original39_XGB',
            'n_train': len(train), 'n_test': len(test), 'train_rows_sha256': ahash(train), 'test_rows_sha256': ahash(test),
            'prediction_path': str(path), 'prediction_sha256': base.sha(path),
            'selection_path': str(selection_path), 'selection_sha256': base.sha(selection_path),
            'complete_path': str(directory/'complete.json'), 'complete_sha256': base.sha(directory/'complete.json'),
            'test_keys_sha256': khash(data.loc[test])}


def freeze(data, x, setting, calendar, indices, domain):
    ab = read(AB/'protocol.json')
    assert ab['source_sha256'] == base.sha(base.SOURCE)
    records, references = {}, {}
    for task in ['forward', 'historical']:
        pairs = ([(o, None) for o in range(2018, 2025)]+[(0, i) for i in range(2016, 2024)]) if task == 'forward' else [(o, i) for o in range(5) for i in [None, 0, 1, 2]]
        for outer, inner in pairs:
            a, b = split(data, calendar, indices, task, outer, inner)
            name = split_name(task, outer, inner)
            original = ab['splits'][task+'/'+name]
            assert ahash(a) == original['train_rows_sha256'] and ahash(b) == original['test_rows_sha256']
            saved = np.load(original['path'])
            np.testing.assert_array_equal(a, saved['train'])
            np.testing.assert_array_equal(b, saved['test'])
            path = OUT/'splits'/task/(name+'.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                old = np.load(path)
                np.testing.assert_array_equal(a, old['train'])
                np.testing.assert_array_equal(b, old['test'])
            else:
                np.savez_compressed(path, train=a, test=b)
            records[task+'/'+name] = {'path': str(path), 'sha256': base.sha(path), 'n_train': len(a), 'n_test': len(b),
                'train_rows_sha256': ahash(a), 'test_rows_sha256': ahash(b),
                'train_keys_sha256': khash(data.loc[a]), 'test_keys_sha256': khash(data.loc[b])}
            if inner is None:
                references[task+'/'+str(outer)] = reference(task, outer, data, a, b)
    p = norm({'version': 'beijing-positive-poisson-trend-v4-20261118',
        'route': FAMILY, 'family': FAMILY, 'source_sha256': base.sha(base.SOURCE),
        'source_keys_sha256': khash(data),
        'producer_sha256': base.sha(__file__), 'source_rows': len(data), 'eligible_PM_rows': 118344,
        'forward_OOF_rows': 84367, 'historical_OOF_rows': 118344, 'target_domain': domain,
        'target': 'Original nonnegative continuous observed CPM concentration in ug/m3; no rounding, logarithm or synthetic samples',
        'setting': setting, 'candidate_catalog': catalog(), 'parameters_by_candidate': {c['id']: parameters(c) for c in catalog()},
        'baseline_parameters': {**POISSON_SETTINGS, 'alpha_values': ALPHAS},
        'baseline_objective': 'mean(exp(eta)-y*eta)+alpha/2*sum(beta**2), eta=scaled_original80_controls @ beta + unpenalized_intercept; equality up to target-only constants',
        'baseline_interpretation': 'Poisson mean quasi-likelihood with log link for nonnegative continuous concentrations; concentrations are not described as counts and no Poisson variance assumption is used for uncertainty',
        'baseline_train_only': 'Every distinct inner/outer training row set independently fits StandardScaler and PoissonRegressor. Same training-set/alpha baseline may be cached across the two tree depths; no outer baseline reused in inner tuning.',
        'positive_boundary': 'Only the Poisson mean baseline is strictly positive. Additive residual XGBoost is unrestricted; final concentration predictions can be negative and are all preserved and scored without clipping.',
        'baseline_stationarity_tolerance': GRADIENT_TOL,
        'baseline_gradient_definition': 'beta gradient=Z.T@(mu-y)/n+alpha*beta; intercept gradient=mean(mu-y); maximum absolute component <= registered tolerance',
        'residual_model': 'Untransformed y-mu training residual, float32 labels; original109 inputs except elapsed_years (108), preserving seasonal/time and all70 station fields',
        'validation_metric': 'original-unit unweighted RMSE of held-out mu(training-only GLM)+residual-tree prediction; Poisson deviance never selects the final model',
        'selection': 'For six candidates use equal mean RMSE of same2 forward prior-year or3 purged-month inner curves at each SAME round. Minimize over candidate and round; tie by candidate order then earliest round. Exactly one family, no outer-score route selection.',
        'budgets': [1000, 2000, 4000],
        'extension_rule': 'If inner winner round>=budget-50, train ALL six candidates and all applicable inner splits at next common budget. Stop after maximum4000.',
        'split_reference_AB_protocol_sha256': base.sha(AB/'protocol.json'), 'splits': records, 'baseline_references': references,
        'forward_rule': 'Seven research years2018..2024; each Mar1 to nextMar1; all earlier observed target rows training; two inner research years outer-2 and outer-1; identical inner-year fits cached.',
        'historical_rule': 'Five immutable monthly outer folds and three inner folds; complete3653-day calendar;14-day purging around test and validation; history interpolation permits earlier/later training dates.',
        'weights': 'Every original allowed observed training station-day weight1; no station averaging or event deletion',
        'planned_outer_fits': 12, 'tasks': ['forward', 'historical'], 'seed': SEED,
        'design_matrix': {'columns': list(x.columns), 'shape': list(x.shape), 'dtype': 'float32', 'values_sha256': ahash(x.to_numpy(dtype=np.float32))},
        'no_C_transport_information': True, 'no_pollutant_inputs': True, 'Kmeans_labels_unchanged_and_not_predictors': True,
        'prior_test_use': 'Exploratory follow-up triggered by already-inspected A/B outer negative-prediction failure; original outer periods are reused temporal benchmarks, not a newly unseen holdout.',
        'explanation': 'Must report positive GLM baseline separately from residual TreeSHAP; log-link baseline has no asserted linear concentration-unit SHAP formula and residual TreeSHAP is not the entire-model explanation.',
        'run_gate': 'Default registration has zero Poisson/Scaler/tree fits. --run requires --scheduled-by-parent and independently passed preflight matching source/protocol/producer hashes; root schedules after C.',
        'evaluation_interface': {'report': 'evaluation/{forward,historical}/independent_evaluation_complete.json',
            'required_fields': ['status', 'task', 'signature', 'protocol_sha256', 'producer_sha256', 'outputs_sha256', 'predictor_inputs_and_prediction_bindings'],
            'metrics_files': ['metrics_all_groups.csv', 'paired_gain_CI.csv'],
            'routes': [FAMILY, 'original39_XGB'], 'cohorts': {'forward': ['forward2018_2024'], 'historical': ['all_valid_source', 'common_research_years2018_2024']}},
        'dependencies_sha256': {str(Path(m.__file__)): base.sha(m.__file__) for m in [base, blocked]},
        'old_results_unchanged': True,
        'runtime': {'python': sys.version.split()[0], 'sklearn': sklearn.__version__, 'xgboost': xgb.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}})
    p['signature'] = digest(p)
    path = OUT/'protocol.json'
    if path.exists():
        assert read(path) == p, 'Frozen D protocol changed'
    else:
        save(path, p)
    ref = data[base.KEYS+['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']].copy()
    if not (OUT/'reference_rows.parquet').exists():
        ref.to_parquet(OUT/'reference_rows.parquet', index=False)
    save(OUT/'registration_complete.json', {'status': 'registered_zero_baseline_zero_tree_fits', 'signature': p['signature'],
         'candidate_count': 6, 'split_count': len(records), 'planned_outer_fits': 12,
         'source_rows': len(data), 'eligible_PM': 118344, 'target_domain': domain,
         'baseline_fit_calls': 0, 'tree_fit_calls': 0, 'GPU_used': False})
    return p


def positive_baseline(data, x, setting, train, task, name, candidate, p):
    folder = OUT/'baselines'/task/name
    folder.mkdir(parents=True, exist_ok=True)
    stem = 'poisson_a'+str(candidate['alpha']).replace('.', 'p')
    path, meta = folder/(stem+'.joblib'), folder/(stem+'.json')
    columns = setting['baseline_features']
    identity = {'signature': p['signature'], 'train_rows_sha256': ahash(train), 'train_keys_sha256': khash(data.loc[train]), 'features': columns,
                'alpha': candidate['alpha'], 'Poisson_parameters': POISSON_SETTINGS, 'target': 'CPM'}
    if meta.exists():
        old = read(meta)
        assert old['identity'] == norm(identity) and old['model_sha256'] == base.sha(path)
        return joblib.load(path), path
    raw = x.loc[train, columns].to_numpy(dtype=np.float64)
    y = data.loc[train, 'CPM'].to_numpy(dtype=np.float64)
    assert np.isfinite(y).all() and (y >= 0).all()
    scaler = StandardScaler()
    z = scaler.fit_transform(raw)
    glm = PoissonRegressor(alpha=float(candidate['alpha']), **POISSON_SETTINGS)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        glm.fit(z, y)
    mean = glm.predict(z)
    assert np.isfinite(mean).all() and (mean > 0).all()
    grad = z.T@(mean-y)/len(y)+float(candidate['alpha'])*glm.coef_
    grad_intercept = float(np.mean(mean-y))
    error = max(float(np.max(np.abs(grad))), abs(grad_intercept))
    assert error <= GRADIENT_TOL, ('Poisson stationarity failed', error, name, candidate['alpha'])
    coef = glm.coef_/scaler.scale_
    intercept = float(glm.intercept_-np.dot(coef, scaler.mean_))
    np.testing.assert_allclose(np.exp(raw@coef+intercept), mean, rtol=1e-11, atol=1e-9)
    result = {'scaler': scaler, 'glm': glm, 'features': columns, 'raw_coef': coef, 'raw_intercept': intercept,
              'training_mean': scaler.mean_, 'training_scale': scaler.scale_,
              'training_mean_positive_prediction': float(mean.mean()), 'identity': norm(identity)}
    joblib.dump(result, path)
    save(meta, {'identity': identity, 'model_sha256': base.sha(path), 'training_rows': len(train),
         'n_iter': int(glm.n_iter_), 'stationarity_max_abs_gradient': error, 'intercept_gradient': grad_intercept,
         'max_abs_beta_gradient': float(np.max(np.abs(grad))), 'training_prediction_min': float(mean.min()),
         'training_prediction_max': float(mean.max()), 'seconds': time.perf_counter()-started,
         'objective_without_target_only_constant': float(np.mean(mean-y*(z@glm.coef_+glm.intercept_))
                                                        +float(candidate['alpha'])/2*np.sum(glm.coef_**2)),
         'scaled_coef': glm.coef_, 'scaled_intercept': float(glm.intercept_),
         'raw_log_coef': coef, 'raw_log_intercept': intercept,
         'scaler_training_mean': scaler.mean_, 'scaler_training_scale': scaler.scale_,
         'beta_gradient': grad, 'training_target_mean': float(y.mean()), 'training_positive_prediction_mean': float(mean.mean()),
         'warnings': [{'category': type(w.message).__name__, 'message': str(w.message)} for w in caught]})
    return result, path


def baseline_predict(model, x, rows):
    prediction = model['glm'].predict(model['scaler'].transform(x.loc[rows, model['features']].to_numpy(dtype=np.float64)))
    assert np.isfinite(prediction).all() and (prediction > 0).all(), 'Nonfinite/underflowed baseline prediction; no clipping or row deletion permitted'
    return prediction


def fit_inner(data, x, setting, calendar, indices, task, outer, inner, candidate, budget, p):
    name = split_name(task, outer, inner)
    folder = OUT/'inner'/task/name/candidate['id']/('b'+str(budget))
    folder.mkdir(parents=True, exist_ok=True)
    seal = folder/'complete.json'
    if seal.exists():
        old = read(seal)
        assert old['signature'] == p['signature'] and old['candidate'] == candidate and old['budget'] == budget
        for f, h in old['files'].items():
            assert base.sha(folder/f) == h
        assert base.sha(old['baseline_path']) == old['baseline_sha256']
        return old
    a, b = split(data, calendar, indices, task, outer, inner)
    positive, path = positive_baseline(data, x, setting, a, task, name, candidate, p)
    offset_train, offset_valid = baseline_predict(positive, x, a), baseline_predict(positive, x, b)
    y = data.loc[b, 'CPM'].to_numpy(dtype=np.float64)
    label = (data.loc[a, 'CPM'].to_numpy(dtype=np.float64)-offset_train).astype(np.float32)
    features = setting['residual_features']
    history = {}
    def evaluate(prediction, matrix):
        return [('original_rmse', float(np.sqrt(np.mean((np.asarray(prediction, dtype=np.float64)+offset_valid-y)**2))))]
    while available_gib() < 2.5:
        time.sleep(20)
    begun = time.perf_counter()
    with gpu_lock():
        train = xgb.DMatrix(x.loc[a, features], label=label, weight=np.ones(len(a)), feature_names=features, nthread=4)
        valid = xgb.DMatrix(x.loc[b, features], label=(y-offset_valid).astype(np.float32), feature_names=features, nthread=4)
        model = xgb.train(parameters(candidate), train, num_boost_round=budget, evals=[(valid, 'validation')],
                          custom_metric=evaluate, evals_result=history, verbose_eval=False)
    curve = np.asarray(history['validation']['original_rmse'], dtype=np.float64)
    assert curve.shape == (budget,) and np.isfinite(curve).all() and model.num_boosted_rounds() == budget
    model.save_model(folder/'model.ubj')
    np.savez_compressed(folder/'curves.npz', RMSE=curve)
    m = norm({'signature': p['signature'], 'task': task, 'split_name': name, 'candidate': candidate, 'budget': budget,
              'features': features, 'n_train': len(a), 'n_validation': len(b), 'train_rows_sha256': ahash(a),
              'validation_rows_sha256': ahash(b), 'transformed_train_labels_sha256': ahash(label),
              'baseline_path': str(path), 'baseline_sha256': base.sha(path), 'parameters': parameters(candidate),
              'files': {f: base.sha(folder/f) for f in ['model.ubj', 'curves.npz']}, 'seconds': time.perf_counter()-begun})
    save(seal, m)
    save(OUT/'progress.json', {'stage': 'inner', 'task': task, 'split': name, 'candidate': candidate['id'],
                             'budget': budget, 'seconds': m['seconds'], 'updated_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    print('POSITIVE_TREND_INNER', task, name, candidate['id'], budget, round(m['seconds'], 2), flush=True)
    del train, valid, model, positive
    gc.collect()
    return m


def choose(data, x, setting, calendar, indices, task, outer, p):
    inner_ids = [int(outer)-2, int(outer)-1] if task == 'forward' else [0, 1, 2]
    budget = 1000
    while True:
        rows = []
        for candidate in catalog():
            curves = []
            for inner in inner_ids:
                m = fit_inner(data, x, setting, calendar, indices, task, outer, inner, candidate, budget, p)
                curves.append(np.load(OUT/'inner'/task/m['split_name']/candidate['id']/('b'+str(budget))/'curves.npz')['RMSE'])
            assert all(len(c) == budget for c in curves)
            mean = np.mean(curves, axis=0)
            index = int(np.argmin(mean))
            rows.append({'candidate': candidate, 'rounds': index+1, 'score': float(mean[index]), 'budget': budget,
                         'inner_scores': [float(c[index]) for c in curves], 'inner_splits': inner_ids})
        rows.sort(key=lambda row: (row['score'], row['candidate']['order'], row['rounds']))
        if rows[0]['rounds'] < budget-50 or budget == 4000:
            return norm(rows[0]), norm(rows)
        budget *= 2


def fit_outer(data, x, setting, calendar, indices, task, outer, choice, candidates, p):
    folder = OUT/'outer'/task/str(outer)/FAMILY
    folder.mkdir(parents=True, exist_ok=True)
    seal = folder/'complete.json'
    if seal.exists():
        old = read(seal)
        assert old['signature'] == p['signature'] and old['choice'] == choice
        for f, h in old['files'].items():
            assert base.sha(folder/f) == h
        assert base.sha(old['baseline_path']) == old['baseline_sha256']
        return old
    a, b = split(data, calendar, indices, task, outer)
    c = choice['candidate']
    positive, path = positive_baseline(data, x, setting, a, task, split_name(task, outer), c, p)
    oa, ob = baseline_predict(positive, x, a), baseline_predict(positive, x, b)
    label = (data.loc[a, 'CPM'].to_numpy(dtype=np.float64)-oa).astype(np.float32)
    features = setting['residual_features']
    while available_gib() < 2.5:
        time.sleep(20)
    begun = time.perf_counter()
    with gpu_lock():
        train = xgb.DMatrix(x.loc[a, features], label=label, weight=np.ones(len(a)), feature_names=features, nthread=4)
        model = xgb.train(parameters(c), train, num_boost_round=choice['rounds'])
        test = xgb.DMatrix(x.loc[b, features], feature_names=features, nthread=4)
        tree = model.predict(test)
    model.save_model(folder/'model.ubj')
    (folder/'native_config.json').write_text(model.save_config(), encoding='utf-8')
    np.save(folder/'train_weights.npy', np.ones(len(a)))
    f = data.loc[b, base.KEYS+['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']].copy().reset_index(drop=True)
    f['prediction'] = tree.astype(np.float64)+ob
    f['trend_prediction'] = ob
    f['baseline_prediction'] = ob
    f['tree_prediction'] = tree
    f['task'] = task
    f['outer_fold'] = outer
    f['family'] = FAMILY
    f['route'] = FAMILY
    assert np.isfinite(f.prediction).all() and f.trend_prediction.gt(0).all()
    f.to_parquet(folder/'predictions.parquet', index=False)
    save(folder/'selection.json', {'signature': p['signature'], 'task': task, 'outer': outer,
         'choice': choice, 'candidate_summaries': candidates, 'selection_uses_outer_scores': False})
    m = norm({'status': 'complete', 'signature': p['signature'], 'task': task, 'outer': int(outer),
              'route': FAMILY, 'choice': choice, 'features': features, 'n_train': len(a), 'n_test': len(b),
              'train_rows_sha256': ahash(a), 'test_rows_sha256': ahash(b),
              'train_keys_sha256': khash(data.loc[a]), 'test_keys_sha256': khash(data.loc[b]),
              'transformed_train_labels_sha256': ahash(label), 'parameters': parameters(c),
              'baseline_path': str(path), 'baseline_sha256': base.sha(path), 'seconds': time.perf_counter()-begun,
              'all_raw_negative_final_predictions_scored': True,
              'files': {name: base.sha(folder/name) for name in ['model.ubj', 'native_config.json', 'train_weights.npy', 'predictions.parquet', 'selection.json']}})
    save(seal, m)
    print('POSITIVE_TREND_OUTER', task, outer, c['id'], choice['rounds'], flush=True)
    del train, test, model, positive
    gc.collect()
    return m


def run(data, x, setting, calendar, indices, p, tasks, preflight):
    q = read(preflight)
    assert q['status'] == 'passed' and q['protocol_signature'] == p['signature']
    assert q['source_sha256'] == p['source_sha256'] and q['producer_sha256'] == base.sha(__file__) == p['producer_sha256']
    save(OUT/'authorized_run_inputs.json', {'signature': p['signature'], 'preflight_path': str(preflight),
         'preflight_sha256': base.sha(preflight), 'parent_schedule_explicit': True,
         'started_utc': pd.Timestamp.now(tz='UTC').isoformat()})
    for task in tasks:
        outer_ids = list(range(2018, 2025)) if task == 'forward' else list(range(5))
        for outer in outer_ids:
            choice, rows = choose(data, x, setting, calendar, indices, task, outer, p)
            fit_outer(data, x, setting, calendar, indices, task, outer, choice, rows, p)
        frames = [pd.read_parquet(OUT/'outer'/task/str(outer)/FAMILY/'predictions.parquet') for outer in outer_ids]
        f = pd.concat(frames, ignore_index=True).sort_values('source_row').reset_index(drop=True)
        expected = data.loc[data.CPM.notna() & (data.custom_year.between(2018, 2024) if task == 'forward' else True)]
        assert len(f) == (84367 if task == 'forward' else 118344) and not f.duplicated(base.KEYS).any()
        pd.testing.assert_frame_equal(expected[base.KEYS+['CPM']].reset_index(drop=True), f[base.KEYS+['CPM']], check_exact=True)
        path = OUT/(task+'_'+FAMILY+'_OOF.parquet')
        f.to_parquet(path, index=False)
        save(OUT/(task+'_training_complete.json'), {'status': 'complete', 'signature': p['signature'], 'task': task,
             'route': FAMILY, 'outer_fits': len(outer_ids), 'rows_per_strategy': len(f), 'selection_uses_outer_scores': False,
             'OOF_sha256': {FAMILY: base.sha(path)}, 'unclipped_nonpositive_predictions': int(f.prediction.le(0).sum())})
    if all((OUT/(task+'_training_complete.json')).exists() for task in ['forward', 'historical']):
        save(OUT/'training_complete.json', {'status': 'complete', 'signature': p['signature'],
             'actual_outer_fits': 12, 'actual_inner_fits': len(list((OUT/'inner').rglob('complete.json'))),
             'baseline_models': len(list((OUT/'baselines').rglob('*.joblib'))), 'old_outputs_unchanged': True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--scheduled-by-parent', action='store_true')
    parser.add_argument('--preflight', type=Path, default=OUT/'independent_preflight_audit.json')
    parser.add_argument('--tasks', nargs='+', choices=['forward', 'historical'], default=['forward', 'historical'])
    args = parser.parse_args()
    assert not args.run or args.scheduled_by_parent, 'Root must explicitly schedule D after independent preflight'
    data, x, setting, calendar, indices, domain = prepare()
    p = freeze(data, x, setting, calendar, indices, domain)
    print('POSITIVE_TREND_REGISTERED_ZERO_FITS', p['signature'], flush=True)
    if args.run:
        run(data, x, setting, calendar, indices, p, args.tasks, args.preflight)


if __name__ == '__main__':
    main()
