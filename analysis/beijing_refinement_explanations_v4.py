"""Registered exact all-OOF explanations for explicitly selected pure-XGB routes.

Default invocation only freezes the explanation plan. --run requires an explicit
route, parent scheduling, and a complete independent historical model audit.
No model training, cluster changes, interaction or threshold bootstrap is done.
"""
from __future__ import annotations
import os
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_key, '2')
from pathlib import Path
import sys, json, hashlib, argparse, gc
from copy import deepcopy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'analysis'))
import beijing_model_training as base
import beijing_explanations as core
import numpy as np
import pandas as pd
import xgboost as xgb

PARENT = ROOT/'outputs/beijing_refinement_20261118'
OUT = PARENT/'explanations'
LABELS = ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
ASSET_DIR = PARENT/'transport_features'
ASSET = ASSET_DIR/'transport_features_all_source_rows.parquet'
ROUTES = ['A_leafwise', 'C_matched', 'C_nested']
CONTROLS = ['年内季节周期', '长期时间趋势', '春节相位', '周内周期', '站点']
TRANSPORT = ['tr_u850_day_mean', 'tr_v850_day_mean', 'tr_omega850_day_mean',
             'tr_src_windcube_prev48', 'tr_src_t_td_prev48', 'tr_src_tp7_mm',
             'tr_src_u700_to_bj_prev48', 'tr_src_upomega700_prev48']
NEW_GROUPS = {'低空气流': TRANSPORT[:2], '低空垂直运动': TRANSPORT[2:3],
              '上游风动力潜势': TRANSPORT[3:4], '上游干燥程度': TRANSPORT[4:5],
              '上游前期降水': TRANSPORT[5:6], '上游朝向北京输送': TRANSPORT[6:7],
              '上游抬升运动': TRANSPORT[7:8]}
COHORTS = ['all_PM_valid_118344', 'paired_PM_O3_115891']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return base.sha(path)


def save(path, value):
    base.save_json(path, value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    default=base.native).encode()).hexdigest()


def csv(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', date_format='%Y-%m-%d', float_format='%.12g')


def ahash(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def spec(route):
    is_c = route.startswith('C_')
    root = PARENT/'transport_models' if is_c else PARENT
    p = read(root/'protocol.json')
    assert p['source_sha256'] == sha(base.SOURCE), 'Model protocol and explanation source differ'
    features = p['setting']['features']
    groups = {g: [f for f in fs if f in features] for g, fs in p['setting']['groups'].items()}
    groups = {g: fs for g, fs in groups.items() if fs}
    assert len(features) == (117 if is_c else 109)
    assert sorted(f for fs in groups.values() for f in fs) == sorted(features)
    assert set(CONTROLS).issubset(groups)
    assert len(groups) == (33 if is_c else 26)
    if is_c:
        assert features[-8:] == TRANSPORT and all(groups[g] == fs for g, fs in NEW_GROUPS.items())
    else:
        assert not any(f.startswith('trend_hinge_') for f in features)
    assert not {'CPM', 'CO3', 'CCO', 'CNO2', 'CSO2', 'Regime_code', 'Kmeans_cluster'} & set(features)
    weather = [g for g in groups if g not in CONTROLS]
    assert len(weather) == (28 if is_c else 21)
    return {'route': route, 'root': root, 'protocol': p, 'features': features, 'groups': groups,
            'weather_groups': weather, 'control_groups': [g for g in groups if g in CONTROLS],
            'model_subdir': route.split('_', 1)[1] if is_c else 'leafwise_XGB',
            'audit_path': root/'evaluation/historical/independent_evaluation_complete.json',
            'weather_denominator_id': 'C_28_weather_groups_including7_transport_groups' if is_c else 'A_21_original_weather_groups',
            'information_set': 'original39_plus70_site_plus8transport_117' if is_c else 'original39_plus70_site_109'}


def prepare_data():
    data, x, settings = base.prepare()
    original = next(s for s in settings if s['target'] == 'CPM' and s['spec'] == 'weather')
    x = x[original['features']].copy()
    assert len(data) == 127225 and int(data.CPM.notna().sum()) == 118344
    assert int((data.CPM.notna() & data.CO3.notna()).sum()) == 115891
    labels = pd.read_parquet(LABELS, columns=['Date', 'Site', 'Regime_code'])
    labels.Date = pd.to_datetime(labels.Date).dt.as_unit('ns')
    assert not labels.duplicated(['Date', 'Site']).any() and labels.Regime_code.nunique() == 8
    joined = data[base.KEYS].merge(labels, on=['Date', 'Site'], how='left', validate='one_to_one', sort=False)
    pd.testing.assert_frame_equal(joined[base.KEYS], data[base.KEYS])
    assert joined.Regime_code.notna().all()
    return data, x, joined[['Date', 'Site', 'Regime_code']]


def matrix(s, data, original):
    if s['route'] == 'A_leafwise':
        assert list(original.columns) == s['features']
        # The A/B producer registered 109 base columns plus three fixed hinges.
        # Rebuild those control-only columns solely to verify the saved design
        # hash; the pure A model and explanation still receive only 109 inputs.
        registered = s['protocol']['design_matrix']
        full = original.copy()
        for knot in s['protocol']['knots']:
            name = 'trend_hinge_'+knot.replace('-', '')
            full[name] = np.maximum((data.Date-pd.Timestamp(knot)).dt.total_seconds().to_numpy()/86400/365.25, 0).astype(np.float32)
        assert list(full.columns) == registered['columns']
        assert ahash(full.to_numpy(dtype=np.float32)) == registered['values_sha256']
        return original
    asset = pd.read_parquet(ASSET)
    asset.Date = pd.to_datetime(asset.Date).dt.as_unit('ns')
    pd.testing.assert_frame_equal(data[base.KEYS], asset[base.KEYS], check_exact=True)
    qa = read(ASSET_DIR/'independent_asset_audit.json')
    assert qa['status'] == 'passed' and qa['asset_sha256'] == sha(ASSET)
    assert qa['source_sha256'] == sha(base.SOURCE)
    assert qa['asset_protocol_sha256'] == sha(ASSET_DIR/'protocol.json')
    assert qa['asset_protocol_signature'] == read(ASSET_DIR/'protocol.json')['protocol_sha256']
    result = original.copy()
    for f in TRANSPORT:
        result[f] = asset[f].to_numpy(dtype=np.float32)
    assert list(result.columns) == s['features'] and not np.isinf(result.to_numpy()).any()
    binding = read(s['root']/'asset_binding.json')
    assert binding['asset_sha256'] == sha(ASSET)
    assert binding['values_sha256'] == ahash(result.to_numpy(dtype=np.float32))
    return result


def register(routes, correction_note=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for route in routes:
        s = spec(route)
        p = s['protocol']
        colors = {g: (None if g in ['近地面风向', '高空风向', '低空气流'] or len(fs) != 1 else fs[0])
                  for g, fs in s['groups'].items()}
        protocol = {'version': 'beijing-exact-pure-XGB-OOF-explanations-v4-20261118',
            'route': route, 'model_protocol_signature': p['signature'],
            'model_protocol_path': str(s['root']/'protocol.json'),
            'model_protocol_sha256': sha(s['root']/'protocol.json'),
            'source_sha256': sha(base.SOURCE), 'clustering_path': str(LABELS), 'clustering_sha256': sha(LABELS),
            'features': s['features'], 'groups': s['groups'], 'feature_columns_count': len(s['features']),
            'weather_groups': s['weather_groups'], 'control_groups': s['control_groups'],
            'kind_by_group': {g: 'control' if g in CONTROLS else 'weather' for g in s['groups']},
            'weather_denominator_id': s['weather_denominator_id'],
            'information_set': s['information_set'],
            'cohorts': {'all_PM_valid_118344': 118344, 'paired_PM_O3_115891': 115891},
            'task': 'historical reconstruction: five immutable purged held-calendar-month outer folds',
            'model_folds': list(range(5)), 'expected_regime_codes_count': 8,
            'eligibility': 'All original observed CPM rows; common cohort additionally observed CO3. No feature-missing row deletion or imputation.',
            'feature_SHAP': 'Exact native XGBoost pred_contribs=True, approx_contribs=False; no background replacement or refitting; preserve native float32 feature SHAP for every held-out row',
            'baseline': 'The native fold-model SHAP bias is preserved for every row; no common artificial expected value across folds',
            'grouping': 'For each row sum signed feature SHAP inside each predefined group using float64, then take abs and average over all cohort rows',
            'all_denominator': 'Sum of mean(abs(row signed group sum)) over ALL weather and control groups in the current cohort/scope',
            'weather_denominator': 'Sum of mean(abs(row signed group sum)) over ALL registered weather groups in the current cohort/scope; excludes time/site controls',
            'control_denominator': 'Sum of mean(abs(row signed group sum)) over all five registered time/site control groups in the current cohort/scope',
            'denominator_comparison': 'C has 28 weather groups versus original/A21; percentages have different denominators and cannot be interpreted as unchanged-definition percent gains',
            'colors': colors,
            'multicomponent_color_rule': 'u850/v850 signed SHAP may be summed but no single scalar colour is invented for low-level airflow. Circular directions and multi-input groups have no single representative colour.',
            'model_audit_expected_path': str(s['audit_path']),
            'run_gate': 'Explicit --run --route plus --scheduled-by-parent; historical independent evaluation status passed; protocol signature and model/OOF/selection SHA bindings must match',
            'GPU_lock': 'Same beijing_explanations.gpu_lock shared tmp/beijing_gpu.lock as training and previous explanations',
            'checks': {'GPU_CPU_contribution_abs_tolerance': .003, 'native_prediction_abs_tolerance': .005,
                       'individual_and_group_additivity_abs_tolerance': .005,
                       'all_original_OOF_keys_exact': True},
            'outputs': ['OOF_feature_SHAP.parquet', 'OOF_grouped_SHAP.parquet', 'group_contributions_all_season_regime.csv',
                        'feature_contributions_all_season_regime.csv', 'cohort_support.csv', 'complete.json'],
            'selection_policy': 'No automatic route selection by outer score; each explicitly authorized route is explained independently',
            'hybrid_boundary': 'B trend-plus-residual is not supported here; it requires explicitly labelled additive linear baseline contributions plus residual TreeSHAP, not pure TreeSHAP',
            'threshold_boundary': 'No new RH/O3 interaction or threshold bootstrap is run. Previously computed thresholds belong to their original models and do not validate these new pure-weather models.',
            'new_transport_scope': 'ERA5 observational/reanalysis transport indices; no WRF-Chem simulations or measured dust quantities are generated',
            'producer_sha256': sha(__file__),
            'dependencies_sha256': {str(Path(m.__file__)): sha(m.__file__) for m in [base, core]}}
        protocol['signature'] = digest(protocol)
        path = OUT/route/'protocol.json'
        if path.exists():
            old = read(path)
            if old != protocol:
                assert correction_note, 'Registered explanation protocol changed; an explicit unexecuted correction note is required'
                assert not (path.parent/'complete.json').exists() and not list((path.parent/'folds').glob('*/complete.json')), 'Cannot change an already executed SHAP protocol'
                archive = path.parent/('protocol_before_correction_'+old['signature'][:12]+'.json')
                if archive.exists():
                    assert read(archive) == old
                else:
                    save(archive, old)
                save(path.parent/('registration_correction_'+protocol['signature'][:12]+'.json'),
                     {'prior_signature': old['signature'], 'new_signature': protocol['signature'],
                      'reason': correction_note, 'no_SHAP_or_training_executed': True,
                      'time_utc': pd.Timestamp.now(tz='UTC').isoformat()})
                save(path, protocol)
        else:
            save(path, protocol)
        save(OUT/route/'registration_complete.json', {'status': 'registered_no_SHAP_no_training',
             'signature': protocol['signature'], 'route': route, 'model_audit_exists': s['audit_path'].exists(),
             'no_explanation_executed': True, 'expected_OOF_rows': 118344, 'paired_target_rows': 115891})
        print('REGISTERED_EXPLANATION', route, protocol['signature'], flush=True)


def normalize_path(value):
    return os.path.normcase(os.path.abspath(str(value)))


def audit_gate(s, audit_path):
    p = read(OUT/s['route']/'protocol.json')
    assert p['producer_sha256'] == sha(__file__) and p['model_protocol_sha256'] == sha(s['root']/'protocol.json')
    assert p['clustering_sha256'] == sha(LABELS) and p['source_sha256'] == sha(base.SOURCE)
    report = read(audit_path)
    assert report['status'] == 'passed' and report['task'] == 'historical', 'Historical independent model evaluation must pass'
    assert report['signature'] == s['protocol']['signature']
    assert report['protocol_sha256'] == sha(s['root']/'protocol.json')
    bindings = {normalize_path(path): value for path, value in report['predictor_inputs_and_prediction_bindings'].items()}
    folds = []
    for fold in range(5):
        folder = s['root']/'outer/historical'/str(fold)/s['model_subdir']
        metadata = read(folder/'complete.json')
        assert metadata['status'] == 'complete' and metadata['signature'] == s['protocol']['signature']
        assert metadata['features'] == s['features']
        if s['route'] == 'A_leafwise':
            assert metadata['choice']['candidate']['family'] == 'leafwise_XGB' and metadata['baseline_path'] is None
        else:
            assert metadata['route'] == s['model_subdir'] and metadata['asset_sha256'] == sha(ASSET)
        files = ['model.ubj', 'predictions.parquet']
        if (folder/'selection.json').exists():
            files.append('selection.json')
        for name in files:
            path = folder/name
            assert metadata['files'][name] == sha(path)
            assert normalize_path(path) in bindings and bindings[normalize_path(path)] == sha(path), ('File not independently audited', path)
        folds.append({'fold': fold, 'folder': str(folder), 'model_sha256': sha(folder/'model.ubj'),
                      'prediction_sha256': sha(folder/'predictions.parquet'), 'complete_sha256': sha(folder/'complete.json')})
    identity = {'explanation_protocol_sha256': sha(OUT/s['route']/'protocol.json'),
                'model_protocol_sha256': sha(s['root']/'protocol.json'), 'independent_audit_path': str(audit_path),
                'independent_audit_sha256': sha(audit_path), 'folds': folds}
    if s['route'].startswith('C_'):
        identity.update(asset_sha256=sha(ASSET), asset_independent_audit_sha256=sha(ASSET_DIR/'independent_asset_audit.json'))
    return identity


def one_fold(s, info, identity, data, x, labels):
    fold = info['fold']
    parent = Path(info['folder'])
    folder = OUT/s['route']/'folds'/str(fold)
    seal = folder/'complete.json'
    local_identity = {'all_inputs': identity, 'fold': info}
    if seal.exists():
        old = read(seal)
        assert old['identity'] == local_identity
        for name, h in old['files'].items():
            assert sha(folder/name) == h
        return pd.read_parquet(folder/'grouped_SHAP.parquet'), pd.read_parquet(folder/'feature_SHAP.parquet')
    folder.mkdir(parents=True, exist_ok=True)
    oof = pd.read_parquet(parent/'predictions.parquet')
    oof.Date = pd.to_datetime(oof.Date).dt.as_unit('ns')
    ids = oof.source_row.to_numpy(dtype=np.int64)
    pd.testing.assert_frame_equal(data.loc[ids, base.KEYS].reset_index(drop=True), oof[base.KEYS], check_exact=True)
    assert data.loc[ids, 'CPM'].notna().all() and len(np.unique(ids)) == len(ids)
    model = xgb.Booster()
    model.load_model(parent/'model.ubj')
    model.set_param({'device': 'cpu', 'nthread': 2})
    assert model.feature_names == s['features']
    with core.gpu_lock():
        terms, bias, prediction, qa = core.feature_contributions(model, None, x.iloc[ids],
                    {'tree_features': s['features']}, s['features'], device='cuda:0')
    # Pure native feature terms are exactly representable by the native float32.
    native_terms = terms.astype(np.float32)
    np.testing.assert_array_equal(native_terms.astype(np.float64), terms)
    native_prediction = oof.prediction.to_numpy(dtype=np.float64)
    prediction_error = float(np.max(np.abs(prediction-native_prediction)))
    individual_error = float(np.max(np.abs(native_terms.sum(axis=1, dtype=np.float64)+bias-native_prediction)))
    assert prediction_error < .005 and individual_error < .005
    keep = base.KEYS+['custom_year', 'get_season', 'network_epoch', 'CPM', 'CO3']
    records = data.loc[ids, keep].reset_index(drop=True).merge(labels, on=['Date', 'Site'], how='left', validate='one_to_one', sort=False)
    pd.testing.assert_frame_equal(records[base.KEYS], oof[base.KEYS], check_exact=True)
    assert records.Regime_code.notna().all()
    records['outer_fold'] = fold
    records['route'] = s['route']
    records['information_set'] = s['information_set']
    records['prediction'] = native_prediction
    records['SHAP_bias'] = bias
    grouped = records.copy()
    index = pd.Index(s['features'])
    for group, columns in s['groups'].items():
        where = index.get_indexer(columns)
        assert (where >= 0).all()
        grouped[group] = native_terms[:, where].sum(axis=1, dtype=np.float64)
    error = float(np.max(np.abs(grouped[list(s['groups'])].sum(axis=1).to_numpy()+bias-native_prediction)))
    assert error < .005
    raw = pd.concat([records, pd.DataFrame(native_terms, columns=['SHAP__'+f for f in s['features']])], axis=1)
    assert all(raw['SHAP__'+f].dtype == np.float32 for f in s['features'])
    grouped.to_parquet(folder/'grouped_SHAP.parquet', index=False)
    raw.to_parquet(folder/'feature_SHAP.parquet', index=False)
    save(seal, {'status': 'complete', 'identity': local_identity, 'n_rows': len(raw), 'route': s['route'], 'fold': fold,
                'native_exact_TreeSHAP': True, 'raw_feature_SHAP_dtype': 'float32', 'group_aggregation_dtype': 'float64',
                'GPU_CPU_QA': qa, 'saved_native_prediction_max_error': prediction_error,
                'individual_SHAP_to_saved_prediction_max_error': individual_error,
                'group_additivity_to_saved_prediction_max_error': error,
                'files': {name: sha(folder/name) for name in ['grouped_SHAP.parquet', 'feature_SHAP.parquet']}})
    print('EXACT_REFINEMENT_SHAP', s['route'], fold, len(raw), flush=True)
    del terms, native_terms, model
    gc.collect()
    return grouped, raw


def summarize(s, grouped, raw):
    groups, weather, controls = list(s['groups']), s['weather_groups'], s['control_groups']
    records, features, support = [], [], []
    feature_group = {f: g for g, fs in s['groups'].items() for f in fs}
    raw_columns = ['SHAP__'+f for f in s['features']]
    for cohort in COHORTS:
        full = grouped if cohort == COHORTS[0] else grouped.loc[grouped.CO3.notna()]
        assert len(full) == (118344 if cohort == COHORTS[0] else 115891)
        scopes = [('all', '全部', full),
                  *[('season', str(name), part) for name, part in full.groupby('get_season', observed=True)],
                  *[('Regime_code', str(name), part) for name, part in full.groupby('Regime_code', observed=True)]]
        assert full.Regime_code.nunique() == 8
        for scope, name, part in scopes:
            absolute = part[groups].abs().mean()
            signed = part[groups].mean()
            total = float(absolute.sum())
            wd = float(absolute[weather].sum())
            cd = float(absolute[controls].sum())
            weather_rank = absolute[weather].rank(ascending=False, method='min')
            control_rank = absolute[controls].rank(ascending=False, method='min')
            common = {'route': s['route'], 'information_set': s['information_set'], 'cohort': cohort,
                      'scope': scope, 'scope_label': name, 'n_rows': len(part), 'n_dates': int(part.Date.nunique()),
                      'weather_denominator_id': s['weather_denominator_id'], 'n_weather_groups': len(weather),
                      'all_group_meanabs_sum': total, 'weather_group_meanabs_sum': wd, 'control_group_meanabs_sum': cd}
            support.append({**common, 'n_outer_folds': int(part.outer_fold.nunique())})
            for group in groups:
                kind = 'control' if group in controls else 'weather'
                records.append({**common, 'feature_group': group, 'kind': kind,
                    'mean_abs_SHAP': float(absolute[group]), 'mean_signed_SHAP': float(signed[group]),
                    'contribution_pct_all': float(100*absolute[group]/total) if total else None,
                    'contribution_pct_weather': float(100*absolute[group]/wd) if group in weather and wd else None,
                    'contribution_pct_control': float(100*absolute[group]/cd) if group in controls and cd else None,
                    'rank_within_kind': float((weather_rank if kind == 'weather' else control_rank)[group]),
                    'group_definition': '+'.join(s['groups'][group]),
                    'operation': 'mean(abs(sum_signed_feature_SHAP_per_row))'})
            feature_values = raw.loc[part.index, raw_columns].to_numpy(dtype=np.float64)
            feature_meanabs = np.abs(feature_values).mean(axis=0)
            feature_signed = feature_values.mean(axis=0)
            for i, feature in enumerate(s['features']):
                group = feature_group[feature]
                features.append({**common, 'feature': feature, 'feature_group': group,
                                 'kind': 'control' if group in controls else 'weather',
                                 'mean_abs_SHAP': float(feature_meanabs[i]), 'mean_signed_SHAP': float(feature_signed[i]),
                                 'not_used_as_group_percentage_denominator': True})
    target = OUT/s['route']
    csv(pd.DataFrame(records), target/'group_contributions_all_season_regime.csv')
    csv(pd.DataFrame(features), target/'feature_contributions_all_season_regime.csv')
    csv(pd.DataFrame(support), target/'cohort_support.csv')
    return len(records), len(features)


def run(route, audit_path):
    s = spec(route)
    identity = audit_gate(s, audit_path or s['audit_path'])
    data, original, labels = prepare_data()
    x = matrix(s, data, original)
    group_parts, raw_parts = [], []
    for fold in identity['folds']:
        group, raw = one_fold(s, fold, identity, data, x, labels)
        group_parts.append(group)
        raw_parts.append(raw)
    grouped = pd.concat(group_parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
    raw = pd.concat(raw_parts, ignore_index=True).sort_values('source_row').reset_index(drop=True)
    expected = data.loc[data.CPM.notna(), base.KEYS].reset_index(drop=True)
    for frame in [grouped, raw]:
        assert len(frame) == 118344 and not frame.duplicated(base.KEYS).any()
        pd.testing.assert_frame_equal(frame[base.KEYS], expected, check_exact=True)
        assert frame.CO3.notna().sum() == 115891 and frame.Regime_code.nunique() == 8
    pd.testing.assert_frame_equal(grouped[base.KEYS], raw[base.KEYS])
    target = OUT/route
    grouped.to_parquet(target/'OOF_grouped_SHAP.parquet', index=False)
    raw.to_parquet(target/'OOF_feature_SHAP.parquet', index=False)
    n_group, n_feature = summarize(s, grouped, raw)
    names = ['OOF_grouped_SHAP.parquet', 'OOF_feature_SHAP.parquet',
             'group_contributions_all_season_regime.csv', 'feature_contributions_all_season_regime.csv', 'cohort_support.csv']
    save(target/'complete.json', {'status': 'complete', 'identity': identity, 'route': route,
         'explanation_protocol_signature': read(target/'protocol.json')['signature'],
         'n_all_PM_OOF_rows': 118344, 'n_paired_PM_O3_rows': 115891, 'n_original_regime_codes': 8,
         'group_summary_rows': n_group, 'feature_summary_rows': n_feature,
         'raw_feature_SHAP_dtype': 'float32', 'all_statistics_use_every_row': True,
         'no_model_training_no_clustering_changes_no_threshold_bootstrap': True,
         'weather_denominator_id': s['weather_denominator_id'],
         'new_model_RH_O3_thresholds_recomputed': False,
         'files': {name: sha(target/name) for name in names}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--route', choices=ROUTES)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--scheduled-by-parent', action='store_true')
    parser.add_argument('--model-audit', type=Path)
    parser.add_argument('--correction-note', help='Explicit note for a correction before any SHAP execution; archives the prior plan')
    args = parser.parse_args()
    assert not args.run or (args.route and args.scheduled_by_parent), 'Run requires an explicitly authorized route and parent schedule'
    assert not (args.run and args.correction_note), 'Register a protocol correction separately from an actual SHAP run'
    register([args.route] if args.route else ROUTES, args.correction_note)
    if args.run:
        run(args.route, args.model_audit)


if __name__ == '__main__':
    main()
