"""Refit fixed annual XGB family winners with two prespecified tail weights."""

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import improve_changsha_models as m


OUT = m.ROOT / 'outputs/changsha_model_improvement_20261108/高值加权消融'
YEARS = list(range(2018, 2025))
FACTORS = [2, 4]


def fit_year(year, data, features, specs, main_out, out, protocol):
    folder = main_out / '逐外年' / str(year)
    checkpoint_path = folder / '完成校验.json'
    checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
    if checkpoint['protocol_signature'] != protocol['protocol_signature']:
        raise ValueError('An annual main checkpoint differs from the fixed protocol.')
    pipeline_path, prediction_path = folder / '外层已拟合管线.json', folder / '年度OOF预测.csv'
    for path in [pipeline_path, prediction_path]:
        if m.sha256(path) != checkpoint['artifact_sha256'][path.name]:
            raise ValueError('The completed annual pipeline or predictions have changed.')
    pipelines = json.loads(pipeline_path.read_text(encoding='utf-8'))
    winners = [row for row in pipelines if row['infoset'] == 'weather_o3' and row['family'] == 'xgb']
    if len(winners) != 1:
        raise ValueError('Exactly one weather_o3 XGB-family inner winner is required.')
    candidate = winners[0]
    start, stop = m.period(year)
    train, original_weights = m.select_training(data, start, candidate['policy'])
    test = data.Date.ge(start) & data.Date.lt(stop)
    if data.loc[train, 'Date'].max() >= data.loc[test, 'Date'].min():
        raise AssertionError('Tail reweighting would overlap the outer test dates.')
    target = data.loc[train, 'CPM'].to_numpy(dtype=float)
    threshold = float(m.np.quantile(target, .9))
    high = target >= threshold
    columns = candidate['tree_features']
    if columns != specs['weather_o3']:
        raise ValueError('The fixed family winner uses a different feature schema.')
    params = m.tree_params(candidate['depth'], candidate['child'], 4)
    expected = protocol['xgb_fixed']
    if any(params[name] != value for name, value in expected.items()):
        raise ValueError('The tail fit parameters differ from the declared main parameters.')
    reference = m.pd.read_csv(prediction_path, parse_dates=['Date'], float_precision='round_trip')
    part = data.loc[test, m.RECORDS].reset_index(drop=True).copy()
    m.pd.testing.assert_frame_equal(part[m.KEYS], reference[m.KEYS], check_exact=True)
    part['outer_year'] = year
    part['pred_tail_baseline_xgb'] = reference['pred_weather_o3__xgb']
    audit = []
    started = perf_counter()
    testing = m.xgb.DMatrix(features.loc[test, columns], nthread=4)
    for factor in FACTORS:
        weights = original_weights * m.np.where(high, factor, 1.)
        weights /= weights.mean()
        m.np.testing.assert_allclose(weights.mean(), 1., rtol=0, atol=1e-12)
        training = m.xgb.DMatrix(features.loc[train, columns], label=target, weight=weights, nthread=4)
        fitted = m.xgb.train(params, training, num_boost_round=int(candidate['selected_rounds']))
        prediction = fitted.predict(testing)
        if not m.np.isfinite(prediction).all():
            raise ValueError('Nonfinite raw tail-weighted predictions.')
        part[f'pred_tail_weight{factor}'] = prediction
        audit.append({
            'outer_year': year, 'factor': factor, 'infoset': 'weather_o3', 'family': 'xgb',
            'candidate_id': candidate['candidate_id'], 'policy': candidate['policy'],
            'rounds': int(candidate['selected_rounds']), 'threshold_P90': threshold,
            'threshold_reference': '该次训练窗的未加权CPM第90百分位，CPM>=P90',
            'n_training': int(train.sum()), 'n_high_training': int(high.sum()), 'n_test': int(test.sum()),
            'training_first': data.loc[train, 'Date'].min(), 'training_last': data.loc[train, 'Date'].max(),
            'test_first': data.loc[test, 'Date'].min(), 'test_last': data.loc[test, 'Date'].max(),
            'original_weight_min': original_weights.min(), 'original_weight_max': original_weights.max(),
            'new_weight_mean': weights.mean(), 'new_weight_min': weights.min(), 'new_weight_max': weights.max(),
            'weight_effective_n': weights.sum() ** 2 / m.np.square(weights).sum(),
            'nonpositive_predictions': int((prediction <= 0).sum()), 'raw_prediction_clipped': False,
            **params,
        })
    record_path = out / '逐折预测' / f'{year}_高值加权预测.csv'
    audit_path = out / '逐折预测' / f'{year}_高值权重与参数.csv'
    m.write_csv(part, record_path)
    m.write_csv(m.pd.DataFrame(audit), audit_path)
    m.save_json({
        'outer_year': year, 'source_sha256': protocol['source_sha256'],
        'main_protocol_signature': protocol['protocol_signature'],
        'main_pipeline_sha256': m.sha256(pipeline_path), 'main_prediction_sha256': m.sha256(prediction_path),
        'candidate': candidate, 'factors': FACTORS, 'elapsed_seconds': perf_counter() - started,
        'artifact_sha256': {path.name: m.sha256(path) for path in [record_path, audit_path]},
    }, out / '逐折预测' / f'{year}_完成校验.json')
    print('TAIL_OUTER_COMPLETE', year, candidate['candidate_id'], candidate['policy'],
          candidate['selected_rounds'], 'threshold', threshold, flush=True)


def run(main_out=m.OUT, out=OUT, watch=False, poll_seconds=20):
    started = perf_counter()
    main_out, out = Path(main_out), Path(out)
    if not 1 <= poll_seconds <= 60:
        raise ValueError('Polling interval must be within 1..60 seconds.')
    protocol_path = main_out / '运行协议.json'
    protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
    if m.sha256(m.SOURCE) != protocol['source_sha256']:
        raise ValueError('The source differs from the fixed main protocol.')
    if protocol['xgb_fixed']['nthread'] != 4:
        raise ValueError('Expected the main four-thread fit settings.')
    data = m.load_records(m.SOURCE)
    features, specs, _ = m.design_matrix(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / '逐折预测').mkdir(exist_ok=True)
    pending = set(YEARS)
    completed = []
    while pending:
        progress = False
        for year in sorted(pending):
            checkpoint = out / '逐折预测' / f'{year}_完成校验.json'
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text(encoding='utf-8'))
                if saved['main_protocol_signature'] != protocol['protocol_signature']:
                    raise ValueError('A tail checkpoint has a different main protocol.')
                for name, digest in saved['artifact_sha256'].items():
                    if m.sha256(out / '逐折预测' / name) != digest:
                        raise ValueError('A completed tail artifact has changed.')
            elif (main_out / '逐外年' / str(year) / '完成校验.json').exists():
                fit_year(year, data, features, specs, main_out, out, protocol)
            else:
                continue
            pending.remove(year)
            completed.append(year)
            progress = True
        if pending:
            if not watch:
                print('TAIL_WAITING_FOR_MAIN', sorted(pending), flush=True)
                return
            if progress:
                print('TAIL_WAITING_FOR_MAIN', sorted(pending), flush=True)
            sleep(poll_seconds)
    records, audits = [], []
    for year in sorted(completed):
        records.append(m.pd.read_csv(out / '逐折预测' / f'{year}_高值加权预测.csv',
                                     parse_dates=['Date'], float_precision='round_trip'))
        audits.append(m.pd.read_csv(out / '逐折预测' / f'{year}_高值权重与参数.csv', float_precision='round_trip'))
    result = m.pd.concat(records, ignore_index=True)
    expected = data.loc[data.custom_year.between(2018, 2024), m.KEYS].reset_index(drop=True)
    m.pd.testing.assert_frame_equal(result[m.KEYS], expected, check_exact=True)
    if len(result) != 24974 or result.duplicated(m.KEYS).any():
        raise AssertionError('The tail ablation must preserve the original OOF sample.')
    m.write_csv(result, out / '高值加权OOF预测.csv')
    m.write_csv(m.pd.concat(audits, ignore_index=True), out / '高值权重训练审计.csv')
    notes = '''# 固定XGBoost家族的高值加权消融

各外年固定新主协议weather_o3信息集XGBoost家族的内层赢家，保留其树参数、轮数及训练历史政策。
在该次训练窗按未加权CPM计算P90，对CPM>=P90记录分别乘2和4，再与原历史政策权重相乘并归一到均值1。
每外年额外拟合2次，无新候选选择、早停或外测调参。对照为同折原pred_weather_o3__xgb。
倍率2与4均保留，按相同OOF样本评价总体误差与高值段偏差的权衡，不以外测成绩选定某倍率。
全部原生预测保留，非负约束仅由独立评分敏感性另行评价。SHAP仍须对应各自原生模型。
'''
    (out / '高值加权消融说明.md').write_text(notes, encoding='utf-8')
    names = ['高值加权OOF预测.csv', '高值权重训练审计.csv', '高值加权消融说明.md']
    m.save_json({
        'source_sha256': protocol['source_sha256'], 'main_protocol_sha256': m.sha256(protocol_path),
        'main_protocol_signature': protocol['protocol_signature'], 'script_sha256': m.sha256(__file__),
        'records': len(result), 'outer_years': YEARS, 'factors': FACTORS, 'additional_tree_fits': 14,
        'candidate_reselection': False, 'raw_prediction_clipped': False,
        'elapsed_seconds_this_invocation': perf_counter() - started,
        'output_sha256': {name: m.sha256(out / name) for name in names},
    }, out / '高值加权消融元数据.json')
    print('TAIL_ABLATION_COMPLETE', len(result), 'rows', out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-out', type=Path, default=m.OUT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=20)
    args = parser.parse_args()
    run(args.main_out, args.out, args.watch, args.poll_seconds)
