"""Remove four CNY controls from fixed, completed v3 global/season routes.

This is a prespecified component ablation, not an independently tuned45-column
model. No outer outcome selects a route, parameter, weight or boosting round.
The owner launches fitting only after all14 main folds are complete.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import train_changsha_weather_optimization_v3 as m

OUT = m.ROOT / 'outputs/changsha_optimization_20261112/春节消融'
VERSION = 'fixed-v3-routes-remove-CNY-v1-20261112'
SPEC = 'weather_history_physics_weekday45_no_CNY'
REMOVED = ['cny_relative_day', 'cny_eve', 'cny_day0', 'cny_week0_6']
STRATEGIES = ['global', 'season_gate']


def prepare():
    data, full_features, full_config, audit, reference = m.prepare()
    features = full_features.drop(columns=REMOVED)
    config = {}
    for old in full_config.values():
        setting = copy.deepcopy(old)
        setting.update(spec=SPEC, features=list(features),
                       groups={g: [c for c in columns if c not in REMOVED]
                               for g, columns in old['groups'].items() if g != '春节相位'},
                       trend_features=[c for c in old['trend_features'] if c not in REMOVED],
                       residual_features=[c for c in old['residual_features'] if c not in REMOVED])
        assert len(setting['features']) == 45 and len(setting['groups']) == 25
        assert len(setting['trend_features']) == 17 and len(setting['residual_features']) == 30
        assert sorted(c for columns in setting['groups'].values() for c in columns) == sorted(features)
        config[f'{setting["target"]}__{SPEC}'] = setting
    assert not any(c in features for c in REMOVED)
    assert all(c in features for c in ['weekday_sin', 'weekday_cos'])
    return data, features, config, audit, reference


def make_protocol(features, config, threads):
    path = m.OUT / '运行协议.json'
    main = json.loads(path.read_text(encoding='utf-8'))
    if m.sha(m.__file__) != main['script_sha256_at_start']:
        raise ValueError('The frozen main code changed.')
    return {'version': VERSION, 'script_sha256_at_start': m.sha(__file__),
            'main_script_sha256': m.sha(m.__file__), 'runtime': m.v2.runtime(),
            'source_sha256': m.sha(m.SOURCE), 'main_protocol': str(path),
            'main_protocol_sha256': m.sha(path), 'main_protocol_signature': main['signature'],
            'CNY_table_sha256': m.sha(m.CNY_TABLE),
            'features_sha256': hashlib.sha256(m.pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest(),
            'configurations': config, 'targets': m.TARGETS, 'outer_years': m.YEARS,
            'source_rows': 35646, 'OOF_rows_per_target': 24974,
            'removed_columns': REMOVED, 'retained_calendar': 'First/second annual harmonics, elapsed_years, site indicators and weekday sin/cos retained.',
            'fixed_selection': 'Consume completed main global and four season_gate selections. Family, history policy, alpha, common rounds, seed and all tree parameters remain unchanged.',
            'training': 'Refit whole-year histories with the same original station-day keys and recency weights. Both Ridge and tree remove CNY controls. No inner fits or reselection.',
            'route': 'Outer gate routing uses only known calendar season and the fixed main inner-selected route.',
            'comparison': 'Conditional ablation of previously selected v3 pipelines; not a newly optimized45-column competitor or an estimate of causal firework effects.',
            'planned_before_any_main_outer_result': True,
            'prediction_only_no_SHAP_requested': True,
            'raw_predictions_unclipped': True, 'fit_threads': threads,
            'outer_workers': 1, 'additional_inner_fits': 0,
            'maximum_outer_tree_fits': 70, 'maximum_outer_Ridge_fits': 42,
            'actual_calls': 'Deduplicate identical candidate+round within each target/year; cache identical Ridge alpha within target/year.',
            'fit_launch': 'Manual single owner only after all14 main checkpoints pass source/signature/artifact hashes.',
            'holdout_scope': 'Retrospective follow-up, same previously inspected2018..2024OOF years; not a new blind test.'}


def check_main_fold(year, target, expected_signature):
    folder = m.OUT / '逐外年' / str(year) / target
    path = folder / '完成校验.json'
    if not path.exists():
        raise RuntimeError(f'Main fold is not complete: {year}/{target}')
    checkpoint = json.loads(path.read_text(encoding='utf-8'))
    if checkpoint['signature'] != expected_signature:
        raise ValueError('Main fold has a different frozen protocol.')
    for name, digest in checkpoint['artifact_sha256'].items():
        if m.sha(folder / name) != digest:
            raise ValueError('A main artifact changed: ' + str(folder / name))
    meta_path = folder / '模型与训练参数.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    return folder, checkpoint, metadata, m.sha(path), m.sha(meta_path)


def fold_run(data, features, setting, year, out, signature, main_signature, threads):
    target = setting['target']
    main_folder, _, main, main_checkpoint_sha, main_metadata_sha = check_main_fold(year, target, main_signature)
    folder = out / '逐外年' / str(year) / target
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'models').mkdir(exist_ok=True)
    checkpoint_path = folder / '完成校验.json'
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        if checkpoint['signature'] != signature or checkpoint['main_checkpoint_sha256'] != main_checkpoint_sha:
            raise ValueError('Ablation protocol or original selection changed.')
        for name, digest in checkpoint['artifact_sha256'].items():
            if m.sha(folder / name) != digest:
                raise ValueError('An ablation artifact changed.')
        print('CNY_ABLATION_REUSE', year, target, flush=True)
        return checkpoint
    started = perf_counter()
    counts = {'outer_XGB_fits': 0, 'outer_Ridge_fits': 0, 'tail_outer_XGB_fits': 0}
    pipelines, ridge_cache, routes, correspondence = {}, {}, {}, []

    def refit(candidate, strategy, season):
        key = f'{candidate["candidate_id"]}_r{candidate["rounds"]}_w1'
        old_key = main['routes'][strategy][season] if strategy == 'season_gate' else main['routes'][strategy]
        if key != old_key:
            raise AssertionError('The main selected candidate and routeID disagree.')
        if key not in pipelines:
            fitted = m.outer_pipeline(candidate, 1, data, features, setting, year, folder,
                                      threads, ridge_cache, counts)
            descriptor = fitted['descriptor']
            descriptor['spec'] = SPEC
            original = main['pipelines'][old_key]
            for name in ['n_training', 'n_test', 'training_first', 'training_last', 'test_first', 'test_last']:
                # Original date bounds were serialized as strings.
                if str(descriptor[name]) != str(original[name]):
                    raise AssertionError('Ablation training/test keys changed: ' + name)
            for name in ['weight_mean', 'weight_min', 'weight_max', 'weight_effective_n']:
                m.np.testing.assert_allclose(descriptor[name], original[name], rtol=0, atol=1e-8)
            train, _ = m.select_training(data, m.period(year)[0], candidate['policy'])
            descriptor['training_keys_sha256'] = hashlib.sha256(m.pd.util.hash_pandas_object(data.loc[train, m.KEYS], index=False).to_numpy().tobytes()).hexdigest()
            descriptor['original_main_pipeline'] = original
            pipelines[key] = fitted
        correspondence.append({'outer_year': year, 'target': target, 'strategy': strategy,
                               'season': season, 'original_pipeline_id': old_key,
                               'ablation_pipeline_id': key, **candidate})
        return key

    routes['global'] = refit(main['selection']['global'], 'global', '')
    routes['season_gate'] = {s: refit(main['selection']['season_gate'][s], 'season_gate', s) for s in m.SEASONS}
    start, stop = m.period(year)
    test = data.Date.ge(start) & data.Date.lt(stop)
    part = data.loc[test, m.RECORDS].reset_index(drop=True)
    part['outer_year'], part['target'], part['spec'] = year, target, SPEC
    part['target_value'] = data.loc[test, target].to_numpy()
    original_prediction = m.pd.read_csv(main_folder / 'OOF预测.csv', parse_dates=['Date'], float_precision='round_trip')
    m.pd.testing.assert_frame_equal(part[m.KEYS], original_prediction[m.KEYS], check_exact=True)
    for strategy in STRATEGIES:
        route = m.np.asarray([routes[strategy][s] for s in part.get_season]) if strategy == 'season_gate' else m.np.repeat(routes[strategy], len(part))
        part['route_' + strategy] = route
        part[f'pred_{strategy}_no_CNY'] = [pipelines[key]['prediction'][i] for i, key in enumerate(route)]
        part[f'pred_{strategy}_with_CNY'] = original_prediction['pred_' + strategy].to_numpy()
    if not m.np.isfinite(part[[f'pred_{s}_{suffix}' for s in STRATEGIES for suffix in ['no_CNY', 'with_CNY']]].to_numpy()).all():
        raise ValueError('Nonfinite raw ablation predictions.')
    m.write_csv(part, folder / 'OOF_春节消融预测.csv')
    m.write_csv(m.pd.DataFrame(correspondence), folder / '主选择与消融模型对应.csv')
    metadata = {'outer_year': year, 'target': target, 'spec': SPEC,
                'removed_columns': REMOVED, 'features': list(features), 'groups': setting['groups'],
                'trend_features': setting['trend_features'], 'residual_features': setting['residual_features'],
                'routes': routes, 'pipelines': {k: p['descriptor'] for k, p in pipelines.items()},
                'main_checkpoint_sha256': main_checkpoint_sha, 'main_metadata_sha256': main_metadata_sha,
                'selection_repeated_or_changed': False, 'counts': counts,
                'metrics': {f'{s}_{suffix}': {**m.metrics(part.target_value, part[f'pred_{s}_{suffix}']),
                                            'nonpositive_count': int(part[f'pred_{s}_{suffix}'].le(0).sum())}
                            for s in STRATEGIES for suffix in ['no_CNY', 'with_CNY']}}
    m.json_write(metadata, folder / '模型与固定选择元数据.json')
    files = [p for p in folder.rglob('*') if p.is_file() and p != checkpoint_path]
    checkpoint = {'signature': signature, 'outer_year': year, 'target': target,
        'main_checkpoint_sha256': main_checkpoint_sha, 'n_test': len(part), 'counts': counts,
        'elapsed_seconds': perf_counter() - started,
        'artifact_sha256': {str(p.relative_to(folder)): m.sha(p) for p in files}}
    m.json_write(checkpoint, checkpoint_path)
    print('CNY_ABLATION_COMPLETE', year, target, counts, f'seconds={perf_counter()-started:.1f}', flush=True)
    return checkpoint


def run(out=OUT, threads=4, protocol_only=False):
    started = perf_counter()
    out = Path(out)
    data, features, config, _, reference = prepare()
    protocol = make_protocol(features, config, threads)
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False, default=m.v2.native).encode('utf-8')).hexdigest()
    protocol['signature'] = signature
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / '运行协议.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise ValueError('Ablation protocol/code/features changed; use a new directory.')
    else:
        m.json_write(protocol, protocol_path)
    manifest = {'keys': m.KEYS, 'targets': m.TARGETS, 'source_rows': 35646, 'OOF_rows_per_target': 24974,
                'spec': SPEC, 'removed': REMOVED,
                'prediction_columns': [f'pred_{s}_{suffix}' for s in STRATEGIES for suffix in ['no_CNY', 'with_CNY']],
                'folds': [{'outer_year': y, 'target': t,
                    'checkpoint_path': str(out / '逐外年' / str(y) / t / '完成校验.json'),
                    'prediction_path': str(out / '逐外年' / str(y) / t / 'OOF_春节消融预测.csv'),
                    'metadata_path': str(out / '逐外年' / str(y) / t / '模型与固定选择元数据.json')}
                    for y in m.YEARS for t in m.TARGETS]}
    m.json_write(manifest, out / '输出schema.json')
    print('CNY_ABLATION_PROTOCOL_READY', signature, 'features', features.shape, flush=True)
    if protocol_only:
        return protocol
    # Refuse to fit even the first fold while any main route is unfinished.
    for year in m.YEARS:
        for target in m.TARGETS:
            check_main_fold(year, target, protocol['main_protocol_signature'])
    checkpoints, pieces, correspondence = [], [], []
    for year in m.YEARS:
        for setting in config.values():
            checkpoints.append(fold_run(data, features, setting, year, out, signature,
                                         protocol['main_protocol_signature'], threads))
            folder = out / '逐外年' / str(year) / setting['target']
            pieces.append(m.pd.read_csv(folder / 'OOF_春节消融预测.csv', parse_dates=['Date'], float_precision='round_trip'))
            correspondence.append(m.pd.read_csv(folder / '主选择与消融模型对应.csv'))
    long = m.pd.concat(pieces, ignore_index=True)
    wide = data.loc[data.custom_year.between(2018, 2024), m.RECORDS].reset_index(drop=True).copy()
    for target in m.TARGETS:
        part = long[long.target.eq(target)].reset_index(drop=True)
        m.pd.testing.assert_frame_equal(part[m.KEYS], reference[m.KEYS], check_exact=True)
        assert len(part) == 24974 and not part.duplicated(m.KEYS).any()
        for strategy in STRATEGIES:
            for suffix in ['no_CNY', 'with_CNY']:
                wide[f'pred_{target}__{strategy}_{suffix}'] = part[f'pred_{strategy}_{suffix}'].to_numpy()
    exports = {'OOF_春节固定选择消融_长表.csv': long, 'OOF_双目标春节固定选择消融.csv': wide,
               '主选择与消融模型对应.csv': m.pd.concat(correspondence, ignore_index=True)}
    for name, table in exports.items():
        m.write_csv(table, out / name)
    counts = {key: sum(c['counts'][key] for c in checkpoints) for key in checkpoints[0]['counts']}
    meta = {'version': VERSION, 'signature': signature, 'main_protocol_signature': protocol['main_protocol_signature'],
            'source_sha256': m.sha(m.SOURCE), 'script_sha256': m.sha(__file__),
            'main_script_sha256': m.sha(m.__file__), 'completed_folds': len(checkpoints),
            'OOF_rows_per_target': 24974, 'counts': counts, 'additional_inner_fits': 0,
            'selection_repeated_or_changed': False, 'raw_prediction_clipped': False,
            'elapsed_seconds': perf_counter() - started,
            'output_sha256': {name: m.sha(out / name) for name in exports},
            'checkpoint_sha256': {f'{c["outer_year"]}/{c["target"]}': m.sha(out / '逐外年' / str(c['outer_year']) / c['target'] / '完成校验.json') for c in checkpoints}}
    m.json_write(meta, out / '春节固定选择消融计算元数据.json')
    print('CNY_ABLATION_ALL_COMPLETE', counts, flush=True)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    run(args.out, args.threads, args.protocol_only)
