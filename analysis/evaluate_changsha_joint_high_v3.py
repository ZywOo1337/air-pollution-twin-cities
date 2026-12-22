"""Evaluate same-station joint high concentrations using sealed paired predictions."""

import argparse
import json
from pathlib import Path

from check_changsha_fixed_case_transfer_v3 import (
    BASE, CORE_META, KEYS, MODELS, OLD, SOURCE, TARGETS, load_predictions,
    load_source, np, pd, read_json, require, sha, track,
)
import check_changsha_fixed_case_transfer_v3 as verified_inputs


OUT = BASE / '同站同日双高评价_v3'
STAGE3_PROTOCOL = OLD / '第三步个例/第三步预冻结协议_v2.json'
SEASONS = ('春季', '夏季', '秋季', '冬季')
YEARS = tuple(range(2018, 2025))
QUANTILES = {'P75': .75, 'P90': .90}
STRATA = ['Site', 'get_season']
REFERENCE = '训练期双高比例参照'


def build_reference(source):
    research_year = source.Date.dt.year - source.Date.dt.month.lt(3).astype(int)
    require(source.custom_year.eq(research_year).all(), 'Research-year boundary differs from March 1.')
    require(set(source.get_season) == set(SEASONS), 'Expected the four frozen seasons.')
    expected_strata = {(site, season) for site in source.Site.unique() for season in SEASONS}
    rows = []
    for year in YEARS:
        cutoff = pd.Timestamp(year, 3, 1)
        train = source.loc[source.Date.lt(cutoff)]
        for (site, season), group in train.groupby(STRATA, sort=True, observed=True):
            for label, quantile in QUANTILES.items():
                thresholds = group[list(TARGETS)].quantile(quantile, interpolation='linear')
                joint_high = group[list(TARGETS)].ge(thresholds).all(axis=1)
                rows.append({'outer_year': year, 'Site': site, 'get_season': season,
                             'quantile': label, 'probability': quantile,
                             'training_n': len(group), 'training_first': group.Date.min(),
                             'training_last': group.Date.max(), 'test_start': cutoff,
                             'threshold_CPM': thresholds['CPM'], 'threshold_CO3': thresholds['CO3'],
                             'training_joint_high_n': int(joint_high.sum()),
                             'training_joint_high_rate': float(joint_high.mean())})
    thresholds = pd.DataFrame(rows)
    for (year, label), group in thresholds.groupby(['outer_year', 'quantile'], observed=True):
        require(set(zip(group.Site, group.get_season)) == expected_strata
                and len(group) == len(expected_strata), f'Missing site-season reference for {year}/{label}.')
    require(thresholds.training_last.lt(thresholds.test_start).all(), 'Thresholds must precede the outer year.')
    require(np.isfinite(thresholds[['threshold_CPM', 'threshold_CO3']]).all().all(), 'Invalid thresholds.')
    return thresholds


def classify(source, predictions, thresholds):
    common = source.loc[source.custom_year.isin(YEARS), KEYS + ['custom_year', 'get_season', 'Regime_code', *TARGETS]].copy()
    common = common.reset_index(drop=True).rename(columns={'custom_year': 'outer_year'})
    for target, frame in predictions.items():
        for model in MODELS:
            common[f'{target}_{model}'] = frame[model].to_numpy()
    for label in QUANTILES:
        cut = thresholds[thresholds['quantile'].eq(label)].set_index(['outer_year', *STRATA])
        index = pd.MultiIndex.from_frame(common[['outer_year', *STRATA]])
        aligned = cut.reindex(index)
        require(aligned.training_n.notna().all(), f'No training reference for some {label} keys.')
        for target in TARGETS:
            column = f'threshold_{target}'
            common[f'{label}_{column}'] = aligned[column].to_numpy()
        common[f'{label}_training_n'] = aligned.training_n.to_numpy()
        common[f'{label}_training_joint_rate'] = aligned.training_joint_high_rate.to_numpy()
        common[f'{label}_observed_joint'] = (
            common.CPM.ge(common[f'{label}_threshold_CPM'])
            & common.CO3.ge(common[f'{label}_threshold_CO3'])
        )
        for model in MODELS:
            common[f'{label}_{model}_joint'] = (
                common[f'CPM_{model}'].ge(common[f'{label}_threshold_CPM'])
                & common[f'CO3_{model}'].ge(common[f'{label}_threshold_CO3'])
            )
    require(len(common) == 24974 and not common.duplicated(KEYS).any(), 'Joint evaluation must retain all 24,974 keys.')
    return common


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else np.nan


def score(common):
    contexts = [('全年', '全部', common)]
    contexts.extend(('季节', season, common[common.get_season.eq(season)]) for season in SEASONS)
    contexts.extend(('研究年', str(year), common[common.outer_year.eq(year)]) for year in YEARS)
    rows = []
    for scope, name, group in contexts:
        for label in QUANTILES:
            observed = group[f'{label}_observed_joint'].to_numpy(dtype=bool)
            for model in [*MODELS, REFERENCE]:
                expected = model == REFERENCE
                if expected:
                    # Independent Bernoulli draws with training-only site-season rates.
                    # Use expected counts analytically, with no simulation seed or fitted classifier.
                    probability = group[f'{label}_training_joint_rate'].to_numpy()
                    tp, fp = probability[observed].sum(), probability[~observed].sum()
                    fn, tn = (1 - probability[observed]).sum(), (1 - probability[~observed]).sum()
                else:
                    predicted = group[f'{label}_{model}_joint'].to_numpy(dtype=bool)
                    tp = int((observed & predicted).sum())
                    fp = int((~observed & predicted).sum())
                    fn = int((observed & ~predicted).sum())
                    tn = int((~observed & ~predicted).sum())
                require(np.isclose(tp + fp + fn + tn, len(group)) and np.isclose(tp + fn, observed.sum()),
                        f'Confusion matrix does not close: {scope}/{name}/{label}/{model}.')
                rows.append({'scope': scope, 'group': name, 'quantile': label, 'model': model,
                             'count_type': 'expected' if expected else 'actual',
                             'n_station_days': len(group), 'n_dates': group.Date.nunique(),
                             'n_observed_joint_high': int(observed.sum()), 'n_predicted_joint_high': tp + fp,
                             'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                             'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
                             'F1': ratio(2 * tp, 2 * tp + fp + fn)})
    return pd.DataFrame(rows)


def format_number(value, digits=3):
    return f'{value:.{digits}f}' if pd.notna(value) else 'NA'


def make_report(scores, thresholds):
    overall = scores[scores.scope.eq('全年')]
    lines = ['# 长沙同站同日相对双高的回测', '',
             '使用两个污染物完全相同的24,974个时间外站点日。每个外测研究年以当年3月1日之前的历史观测，按站点和季节分别计算PM₂.₅及O₃的P75和P90。',
             f'每个站点和季节有{thresholds.training_n.min()}至{thresholds.training_n.max()}条训练记录。两个浓度都达到对应阈值即为双高，观测和模型预测使用同一阈值。', '',
             '前版和新版均使用原保存的连续浓度预测。表中训练比例参照按各站点和季节在训练期的双高比例计算期望混淆计数，指标取期望计数的比值。', '',
             '| 门槛 | 模型 | 观测双高 | 预测双高 | 命中 | 精确率 | 召回率 | F1 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in overall.itertuples(index=False):
        label = MODELS.get(row.model, row.model)
        digits = 1 if row.count_type == 'expected' else 0
        lines.append(f'| {row.quantile} | {label} | {row.n_observed_joint_high} | '
                     f'{row.n_predicted_joint_high:.{digits}f} | {row.TP:.{digits}f} | '
                     f'{format_number(row.precision)} | {format_number(row.recall)} | {format_number(row.F1)} |')
    lines += ['', '第三步观测个例筛查以跨年参考分位数及连续多站支持识别过程。本表以每个外测年开始前的阈值评价站点日相对双高的识别能力。零预测双高时精确率记为NA。', '']
    return '\n'.join(lines)


def run(check_only=False):
    fingerprints = {}
    protocol = read_json(STAGE3_PROTOCOL, fingerprints)
    require(protocol['primary']['quantile'] == .75
            and protocol['primary']['pollutant_reference'] == 'all original years within Site × season',
            'Original observational-screening rule differs.')
    helper = Path(verified_inputs.__file__).resolve()
    track(helper, fingerprints)
    source = load_source(protocol['input_fingerprints']['source']['sha256'], fingerprints)
    thresholds = build_reference(source)
    support = {'source_rows': len(source), 'source_sites': int(source.Site.nunique()),
               'threshold_strata': len(thresholds), 'min_training_n': int(thresholds.training_n.min()),
               'max_training_n': int(thresholds.training_n.max()), 'core_ready': CORE_META.exists()}
    if check_only:
        print(json.dumps({**support, 'outputs_written': 0, 'model_fits': 0}, ensure_ascii=False), flush=True)
        return
    predictions = load_predictions(source, fingerprints)
    common = classify(source, predictions, thresholds)
    scores = score(common)
    require(len(scores) == 96, 'Expected 12 evaluation contexts, two quantiles and four methods.')
    for path, expected in list(fingerprints.items()):
        track(path, fingerprints, expected)

    OUT.mkdir(parents=True, exist_ok=True)
    files = {'训练期站点季节双目标分位数.csv': thresholds,
             '全部同键双高判定.csv': common, '双高识别分层评分.csv': scores}
    for name, frame in files.items():
        temp = OUT / (name + '.tmp')
        frame.to_csv(temp, index=False, encoding='utf-8-sig', float_format='%.12g')
        temp.replace(OUT / name)
    report = OUT / '长沙相对双高识别结果.md'
    report.write_text(make_report(scores, thresholds), encoding='utf-8')
    manifest = {'status': 'complete', **support, 'common_keys': len(common), 'model_fits': 0,
                'score_rows': len(scores), 'quantiles': QUANTILES, 'threshold_interpolation': 'linear',
                'threshold_reference': 'same site and season, observed rows strictly before outer-year March 1',
                'joint_label': 'both concentrations >= their own observed training thresholds on the same key',
                'reference_counts': 'analytical expected confusion counts using site-season training joint rate',
                'threshold_tuning': False, 'case_reselection': False, 'source_sha256': fingerprints[SOURCE],
                'script_sha256': sha(Path(__file__)),
                'input_sha256': {str(path): value for path, value in fingerprints.items()},
                'output_sha256': {name: sha(OUT / name) for name in [*files, report.name]}}
    meta = OUT / '双高评价元数据.json'
    temporary = meta.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(meta)
    print('JOINT_HIGH_EVALUATION_COMPLETE', len(common), len(scores), str(OUT), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Check reference coverage without producing artifacts.')
    run(parser.parse_args().check_inputs)
