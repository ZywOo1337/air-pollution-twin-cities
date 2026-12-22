"""Prespecified two-stage inner selection of risk-constrained tail blends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import improve_changsha_models as main
from test_changsha_history_features import digest, write_json

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = main.ROOT / 'outputs/changsha_model_improvement_20261108/高值平衡消融'
TAIL = main.ROOT / 'outputs/changsha_model_improvement_20261108/高值加权消融'
YEARS = list(range(2018, 2025))
KEYS = ['source_excel_row', 'Date', 'Site']
CANDIDATES = [(0., 0)] + [(value, weight) for value in [.25, .5, .75, 1.] for weight in [2, 4]]
CAPS = {'strict': 1., '5pct': 1.05}


def save_table(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g')


def rules(source_hash, main_meta, threads):
    return {
        'source_sha256': source_hash, 'main_protocol_signature': main_meta['protocol_signature'],
        'post_hoc_risk_balancing_experiment': True,
        'reason': 'Added after inspecting prior aggregate improvement and weaker P90-tail performance.',
        'information_set': 'weather_o3', 'outer_years': YEARS,
        'base_component': 'Original single-seed inner-selected complete weather_o3 pipeline.',
        'tail_component': 'Same outer-fold fixed XGB-family winner, with training P90 weights 2 or 4.',
        'inner_refits': 'For outer Y, refit those fixed configurations on strictly prior data for '
                        'validation years Y-2 and Y-1. No candidate or round reselection.',
        'evaluation_threshold': 'Each inner validation year uses unweighted PM P90 from all source '
                                'records strictly before that inner year, regardless of training-history policy.',
        'tail_training_threshold': 'For consistency with saved outer tail models, weighting P90 is '
                                   'computed on the policy-selected training rows. Multiply original history '
                                   'weights by 2/4 for CPM>=P90, then normalize to mean 1.',
        'candidates': [{'lambda': value, 'tail_weight': factor} for value, factor in CANDIDATES],
        'formula': '(1-lambda)*main_selected_prediction + lambda*tail_weighted_prediction',
        'risk_caps': CAPS,
        'risk_constraint': 'Mean of two inner full-sample RMSE values <= lambda0 mean RMSE times cap.',
        'risk_scope': 'The cap applies to the mean inner validation score, without guaranteeing '
                      'each validation year or a future outer-year score.',
        'objective': 'Within each cap, minimize the mean of two inner P90-subset RMSE values.',
        'ties': ['smaller mean overall RMSE', 'smaller lambda', 'smaller tail weight'],
        'missing_inner_tail_support': 'Select lambda0 if either inner validation year has no evaluable high rows.',
        'outer_evaluation': 'Apply both cap-specific selections to saved outer component predictions. '
                            'No new outer fits, no clipping and no outer-label selection.',
        'two_stage_inner_reuse': 'The base configuration and blend choice reuse the two inner validation years. '
                                'The outer year remains untouched by these choices.',
        'threads_per_fit': threads, 'parallel_inner_years': 2,
        'scope': 'Nine fixed blends and two fixed caps complete this finite diagnostic.',
    }


def inner_components(data, features, trend, specs, residual_specs, outer, inner, selected, xgb_config,
                     out, source_hash, threads):
    folder = out / '内层重放' / str(outer) / str(inner)
    folder.mkdir(parents=True, exist_ok=True)
    check_path, prediction_path = folder / '完成校验.json', folder / '组件原生预测.csv'
    signature = {'source_sha256': source_hash, 'selected': selected, 'xgb': xgb_config,
                 'outer': outer, 'inner': inner, 'threads': threads}
    if check_path.exists():
        check = json.loads(check_path.read_text(encoding='utf-8'))
        if check['signature'] != signature:
            raise ValueError('A cached inner-refit configuration differs')
        if digest(prediction_path) != check['prediction_sha256']:
            raise ValueError('A cached inner prediction changed')
        return pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip'), check['fit_audit']
    start, stop = main.period(inner)
    valid = data.Date.ge(start) & data.Date.lt(stop)
    all_prior = data.loc[data.Date.lt(start)]
    evaluation_p90 = float(all_prior.CPM.quantile(.9)) if len(all_prior) else np.nan
    counts = {'xgb_train_calls': 0, 'ridge_train_calls': 0}
    replay_config = {**selected, 'configuration_origin_outer_year': outer, 'outer_year': inner}
    main_folder = folder / '主选管线'
    main_folder.mkdir(exist_ok=True)
    prediction, _, _, selected_audit = main.outer_fit(
        replay_config, data, features, trend, specs, residual_specs, 'weather_o3', inner,
        main_folder, threads, counts, {}
    )
    part = data.loc[valid, [*KEYS, 'custom_year', 'get_season', 'CPM']].reset_index(drop=True)
    part['configuration_outer_year'] = outer
    part['inner_validation_year'] = inner
    part['evaluation_train_P90'] = evaluation_p90
    part['high_inner_training_P90'] = part.CPM.ge(evaluation_p90)
    part['pred_main'] = prediction
    audits = [{
        'configuration_outer_year': outer, 'inner_validation_year': inner, 'component': 'main_selected',
        'family': selected['family'], 'candidate_id': selected['candidate_id'], 'policy': selected['policy'],
        'rounds': selected['selected_rounds'], 'n_train': selected_audit['n_training'],
        'training_first': selected_audit['training_first'], 'training_last': selected_audit['training_last'],
        'validation_first': part.Date.min(), 'validation_last': part.Date.max(),
        'n_validation': len(part), 'evaluation_P90_all_prior': evaluation_p90,
        'evaluation_all_prior_n': len(all_prior), 'n_validation_P90': int(part.high_inner_training_P90.sum()),
        'tail_weighting_P90': np.nan,
    }]
    train, original_weights = main.select_training(data, start, xgb_config['policy'])
    target = data.loc[train, 'CPM'].to_numpy(dtype=float)
    weighting_p90 = float(np.quantile(target, .9))
    if data.loc[train, 'Date'].max() >= part.Date.min():
        raise AssertionError('Inner tail training overlaps the validation dates')
    columns = xgb_config['tree_features']
    if columns != specs['weather_o3']:
        raise ValueError('The fixed XGB-family configuration uses unexpected inputs')
    params = main.tree_params(xgb_config['depth'], xgb_config['child'], threads)
    testing = xgb.DMatrix(features.loc[valid, columns], nthread=threads)
    for factor in [2, 4]:
        weights = original_weights * np.where(target >= weighting_p90, factor, 1.)
        weights /= weights.mean()
        training = xgb.DMatrix(features.loc[train, columns], label=target, weight=weights, nthread=threads)
        model = xgb.train(params, training, num_boost_round=int(xgb_config['selected_rounds']))
        fitted = model.predict(testing).astype(float)
        if not np.isfinite(fitted).all():
            raise ValueError('Nonfinite inner tail prediction')
        part[f'pred_tail_weight{factor}'] = fitted
        model.save_model(folder / f'高值权重{factor}.ubj')
        audits.append({
            'configuration_outer_year': outer, 'inner_validation_year': inner,
            'component': f'tail_weight{factor}', 'family': 'xgb',
            'candidate_id': xgb_config['candidate_id'], 'policy': xgb_config['policy'],
            'rounds': xgb_config['selected_rounds'], 'n_train': int(train.sum()),
            'training_first': data.loc[train, 'Date'].min(), 'training_last': data.loc[train, 'Date'].max(),
            'validation_first': part.Date.min(), 'validation_last': part.Date.max(),
            'n_validation': len(part), 'evaluation_P90_all_prior': evaluation_p90,
            'evaluation_all_prior_n': len(all_prior), 'n_validation_P90': int(part.high_inner_training_P90.sum()),
            'tail_weighting_P90': weighting_p90, 'tail_weight_factor': factor,
            'high_training_rows': int((target >= weighting_p90).sum()),
            'weight_mean': weights.mean(), **params,
        })
    save_table(part, prediction_path)
    # JSON round-tripping normalizes timestamps for reproducible checkpoint comparisons.
    write_json(check_path, {
        'signature': signature, 'prediction_sha256': digest(prediction_path),
        'fit_audit': audits, 'training_calls': {
            'xgb': counts['xgb_train_calls'] + 2, 'ridge': counts['ridge_train_calls']
        }
    })
    print('TAIL_BALANCE_INNER_READY', outer, inner, selected['family'], int(part.high_inner_training_P90.sum()), flush=True)
    return part, audits


def candidate_scores(inner_frames, outer):
    per_inner, aggregate = [], []
    for value, factor in CANDIDATES:
        candidate_id = 'main_lambda0' if value == 0 else f'weight{factor}_lambda{int(value*100):03d}'
        full_values, high_values = [], []
        for part in inner_frames:
            fitted = part.pred_main.to_numpy(dtype=float) if value == 0 else (
                (1-value)*part.pred_main.to_numpy(dtype=float)
                + value*part[f'pred_tail_weight{factor}'].to_numpy(dtype=float)
            )
            residual = fitted - part.CPM.to_numpy()
            high = part.high_inner_training_P90.to_numpy(dtype=bool)
            full_rmse = float(np.sqrt(np.square(residual).mean()))
            high_rmse = float(np.sqrt(np.square(residual[high]).mean())) if high.any() else np.nan
            full_values.append(full_rmse)
            high_values.append(high_rmse)
            per_inner.append({
                'outer_year': outer, 'candidate_id': candidate_id, 'lambda': value, 'tail_weight': factor,
                'inner_validation_year': int(part.inner_validation_year.iloc[0]), 'n_validation': len(part),
                'evaluation_train_P90': part.evaluation_train_P90.iloc[0], 'n_P90': int(high.sum()),
                'overall_RMSE': full_rmse, 'P90_RMSE': high_rmse,
            })
        aggregate.append({
            'outer_year': outer, 'candidate_id': candidate_id, 'lambda': value, 'tail_weight': factor,
            'mean_inner_overall_RMSE': float(np.mean(full_values)),
            'mean_inner_P90_RMSE': float(np.mean(high_values)),
            'both_inner_P90_supported': bool(np.isfinite(high_values).all()),
        })
    baseline = aggregate[0]['mean_inner_overall_RMSE']
    choices = []
    for name, cap in CAPS.items():
        for row in aggregate:
            row['overall_ratio_to_main'] = row['mean_inner_overall_RMSE'] / baseline
            row['feasible_' + name] = row['mean_inner_overall_RMSE'] <= baseline * cap + 1e-12
        supported = aggregate[0]['both_inner_P90_supported']
        feasible = [row for row in aggregate if row['feasible_' + name] and row['both_inner_P90_supported']]
        chosen = min(feasible, key=lambda row: (
            row['mean_inner_P90_RMSE'], row['mean_inner_overall_RMSE'], row['lambda'], row['tail_weight']
        )) if supported and feasible else aggregate[0]
        choices.append({**chosen, 'risk_constraint': name, 'risk_cap': cap,
                        'selection_reason': 'inner_risk_constrained_tail_minimum' if supported
                        else 'missing_inner_tail_support_choose_main'})
        for row in aggregate:
            row['selected_' + name] = row['candidate_id'] == chosen['candidate_id']
    return per_inner, aggregate, choices


def run(out, threads, protocol_only=False):
    out.mkdir(parents=True, exist_ok=True)
    main_protocol_path = main.OUT / '运行协议.json'
    main_meta_path = main.OUT / '改进验证计算元数据.json'
    main_meta = json.loads(main_meta_path.read_text(encoding='utf-8'))
    main_protocol = json.loads(main_protocol_path.read_text(encoding='utf-8'))
    if digest(Path(main.__file__)) != main_meta['script_sha256']:
        raise ValueError('The shared main-pipeline implementation differs from its fitted metadata')
    tail_meta_path = TAIL / '高值加权消融元数据.json'
    tail_meta = json.loads(tail_meta_path.read_text(encoding='utf-8'))
    source_hash = digest(main.SOURCE)
    if source_hash != main_meta['source_sha256'] or source_hash != tail_meta['source_sha256']:
        raise ValueError('Source does not match main and tail inputs')
    if tail_meta['main_protocol_signature'] != main_meta['protocol_signature']:
        raise ValueError('Main and tail models use different fixed protocols')
    write_json(out / '高值平衡实验协议.json', rules(source_hash, main_meta, threads))
    if protocol_only:
        print('TAIL_BALANCE_PROTOCOL_READY', str(out), flush=True)
        return
    started = perf_counter()
    data = main.load_records(main.SOURCE)
    features, specs, _ = main.design_matrix(data)
    trend = main.trend_features(features)
    residual_specs = {info: [c for c in specs[info]
                            if c not in ['elapsed_years', 'doy_sin', 'doy_cos'] and not c.startswith('site_')]
                      for info in main.PRIMARY}
    main_prediction_path = main.OUT / '年度时间外OOF_全部站点日预测.csv'
    tail_prediction_path = TAIL / '高值加权OOF预测.csv'
    if digest(main_prediction_path) != main_meta['output_prediction_sha256']:
        raise ValueError('Main OOF prediction fingerprint changed')
    if digest(tail_prediction_path) != tail_meta['output_sha256'][tail_prediction_path.name]:
        raise ValueError('Tail OOF prediction fingerprint changed')
    original = pd.read_csv(main_prediction_path, parse_dates=['Date'], float_precision='round_trip')
    tail = pd.read_csv(tail_prediction_path, parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(original[KEYS], tail[KEYS])
    expected = data.loc[data.Date.ge('2018-03-01') & data.Date.lt('2025-03-01'), KEYS].reset_index(drop=True)
    pd.testing.assert_frame_equal(original[KEYS], expected)
    result = original[[*KEYS, 'outer_year', 'custom_year', 'get_season', 'Regime_code', 'CPM']].copy()
    result['pred_main_selected'] = original.pred_weather_o3
    for factor in [2, 4]:
        result[f'pred_tail_weight{factor}'] = tail[f'pred_tail_weight{factor}']
    for suffix in CAPS:
        result['pred_tail_balanced_' + suffix] = np.nan
    all_inner, audits, inner_scores, candidates, selections, configurations = [], [], [], [], [], []
    for outer in YEARS:
        folder = main.OUT / '逐外年' / str(outer)
        pipelines_path = folder / '外层已拟合管线.json'
        checkpoint = json.loads((folder / '完成校验.json').read_text(encoding='utf-8'))
        if digest(pipelines_path) != checkpoint['artifact_sha256'][pipelines_path.name]:
            raise ValueError('An outer selected-configuration list changed')
        pipelines = json.loads(pipelines_path.read_text(encoding='utf-8'))
        selected = [row for row in pipelines if row['infoset'] == 'weather_o3'
                    and row['selected_overall_inside_inner']]
        xgb_candidates = [row for row in pipelines if row['infoset'] == 'weather_o3' and row['family'] == 'xgb']
        if len(selected) != 1 or len(xgb_candidates) != 1:
            raise ValueError('One selected complete pipeline and one XGB-family winner are required')
        selected, xgb_config = selected[0], xgb_candidates[0]
        configurations.append({'outer_year': outer, 'main': selected, 'tail_xgb': xgb_config,
                               'pipeline_metadata_sha256': digest(pipelines_path)})
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(inner_components, data, features, trend, specs, residual_specs,
                                    outer, inner, selected, xgb_config, out, source_hash, threads)
                    for inner in [outer-2, outer-1]]
            completed = [job.result() for job in jobs]
        frames = [entry[0] for entry in completed]
        all_inner.extend(frames)
        for _, audit in completed:
            audits.extend(audit)
        per_inner, aggregate, choices = candidate_scores(frames, outer)
        inner_scores.extend(per_inner)
        candidates.extend(aggregate)
        selections.extend(choices)
        outer_mask = result.outer_year.eq(outer)
        for choice in choices:
            value, factor, suffix = choice['lambda'], choice['tail_weight'], choice['risk_constraint']
            blended = result.loc[outer_mask, 'pred_main_selected'] if value == 0 else (
                (1-value)*result.loc[outer_mask, 'pred_main_selected']
                + value*result.loc[outer_mask, f'pred_tail_weight{factor}']
            )
            result.loc[outer_mask, 'pred_tail_balanced_' + suffix] = blended
            result.loc[outer_mask, 'lambda_' + suffix] = value
            result.loc[outer_mask, 'tail_weight_' + suffix] = factor
        print('TAIL_BALANCE_SELECTION', outer, [
            (c['risk_constraint'], c['lambda'], c['tail_weight'], c['mean_inner_P90_RMSE'])
            for c in choices
        ], flush=True)
        save_table(pd.DataFrame(selections), out / '高值平衡内层选择.csv')
    if len(result) != 24974 or result[['pred_tail_balanced_' + name for name in CAPS]].isna().any().any():
        raise ValueError('Every original OOF row must receive both cap-specific predictions')
    tables = {
        '高值平衡OOF预测.csv': result,
        '高值平衡内层组件预测.csv': pd.concat(all_inner, ignore_index=True),
        '高值平衡逐内年候选风险.csv': pd.DataFrame(inner_scores),
        '高值平衡内层候选表.csv': pd.DataFrame(candidates),
        '高值平衡内层选择.csv': pd.DataFrame(selections),
        '高值平衡训练日期与阈值审计.csv': pd.DataFrame(audits),
    }
    for filename, table in tables.items():
        save_table(table, out / filename)
    write_json(out / '固定基组件配置.json', configurations)
    metadata = {
        'source_sha256': source_hash, 'main_protocol_sha256': digest(main_protocol_path),
        'main_metadata_sha256': digest(main_meta_path), 'main_predictions_sha256': digest(main_prediction_path),
        'executed_main_script_sha256': digest(Path(main.__file__)),
        'tail_metadata_sha256': digest(tail_meta_path), 'tail_predictions_sha256': digest(tail_prediction_path),
        'protocol_sha256': digest(out / '高值平衡实验协议.json'),
        'records': len(result), 'dates': result.Date.nunique(), 'outer_years': YEARS,
        'inner_component_refits': len(audits),
        'inner_tree_fits': sum(row['family'] != 'ridge' for row in audits),
        'inner_ridge_fits': sum(row['component'] == 'main_selected' and row['family'] in ['ridge', 'hybrid']
                                 for row in audits),
        'additional_outer_fits': 0,
        'all_original_OOF_keys_retained': True, 'outer_labels_used_to_select_lambda': False,
        'outer_components': 'Saved single-seed main selected complete pipeline and saved tail-weight2/4 models.',
        'both_caps_reported': True, 'raw_unclipped_predictions': True,
        'post_hoc_risk_balancing_experiment': True,
        'mixture_arithmetic': 'Float64 component predictions and mixture arithmetic.',
        'output_sha256': {filename: digest(out / filename) for filename in tables},
        'component_configuration_sha256': digest(out / '固定基组件配置.json'),
        'script_sha256': digest(Path(__file__)), 'elapsed_seconds': perf_counter()-started,
    }
    write_json(out / '高值平衡计算元数据.json', metadata)
    print('TAIL_BALANCE_COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--protocol-only', action='store_true')
    args = parser.parse_args()
    run(args.out, args.threads, args.protocol_only)
