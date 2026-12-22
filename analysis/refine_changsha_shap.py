"""Build matched Changsha SHAP diagnostics for three PM2.5 specifications."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

import numpy as np
import pandas as pd

from changsha_shap_block_diagnostics import paired_cell_bootstrap, rank_bootstrap
from model_changsha_pm25_ozone import OUT as MODEL_DIR, FEATURE_GROUPS, SEASONS, TEST_START, design_matrix, load_records
from report_changsha_shap_comparison import OUT as EARLIER_SHAP, KEYS, bins, labels, save_csv, summarize_features, verify_sha

OUT = ROOT / 'outputs' / 'changsha_shap_refined_20261107'
NO_TIME = 'weather_o3_no_calendar'
MODELS = ('weather_o3', 'gases_o3', NO_TIME)
MODEL_LABELS = {'weather_o3': '主模型', 'gases_o3': '加入 CO、NO₂、SO₂', NO_TIME: '去掉时间特征'}
MODEL_COLORS = {'weather_o3': '#0072B2', 'gases_o3': '#D55E00', NO_TIME: '#008267'}
GROUPS = ['全部', *SEASONS]
LEVELS = [70, 75, 80]
MIN_RECORDS = 30
MIN_DATES = 10
BLOCK_DAYS = 14
REPEATS = 2000
SHARED = [f for f in FEATURE_GROUPS if f not in ['年内季节周期', '长期时间趋势']] + ['O₃']
PAIR = {model: model + '_2Phi_RH_O3' for model in MODELS}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_aligned(path, source_test, expected_hash):
    verify_sha(path, expected_hash)
    frame = pd.read_csv(path, parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(source_test[KEYS], frame[KEYS])
    return frame


def input_frames(model_dir, earlier, no_time, source_override):
    training = read_json(model_dir / '建模元数据.json')
    calculation = read_json(earlier / 'SHAP交互计算元数据.json')
    sensitivity = read_json(no_time / '无时间特征建模元数据.json')
    box = read_json(earlier / '分箱与图件元数据.json')
    source = source_override if source_override is not None else Path(training['source'])
    expected = training['source_sha256']
    verify_sha(source, expected)
    verify_sha(model_dir / '建模元数据.json', sensitivity['reference_training_metadata_sha256'])
    if any(m['source_sha256'] != expected for m in [calculation, sensitivity, box]):
        raise ValueError('The three specifications must use identical source records.')
    data = load_records(source)
    is_test = data.Date.ge(TEST_START)
    train = data.loc[~is_test].reset_index(drop=True)
    test = data.loc[is_test].reset_index(drop=True)
    features, _, _ = design_matrix(data)
    features = features.loc[is_test].reset_index(drop=True)
    ordinary = {}
    for model in MODELS:
        filename = f'测试集_SHAP_{model}.csv'
        if model == NO_TIME:
            directory, fingerprint = no_time, sensitivity['output_csv_sha256'][filename]
            model_hash = sensitivity['model_sha256']
        else:
            directory, fingerprint = model_dir, calculation['models'][model]['saved_shap_sha256']
            model_hash = calculation['models'][model]['sha256']
        verify_sha(directory / '模型' / (model + '.ubj'), model_hash)
        ordinary[model] = read_aligned(directory / filename, test, fingerprint)
    base_pair = read_aligned(earlier / calculation['output_csv'], test, calculation['output_csv_sha256'])
    filename = '测试集_湿度臭氧SHAP交互.csv'
    new_pair = read_aligned(no_time / filename, test, sensitivity['output_csv_sha256'][filename])
    for model, column in PAIR.items():
        frame = new_pair if model == NO_TIME else base_pair
        test[column] = frame[column]
        np.testing.assert_allclose(2 * frame[model + '_Phi_RH_O3'], test[column], atol=1e-8, rtol=1e-8)
    scores = pd.concat([pd.read_csv(directory / '测试集模型指标.csv') for directory in [model_dir, no_time]], ignore_index=True)
    scores = scores[scores.model.isin(MODELS)].reset_index(drop=True)
    return train, test, features, ordinary, scores, training, box


def descriptive_support(train, test):
    rows, cuts = [], {}
    for percentile in LEVELS:
        cutoff = train[['Day_RH', 'CO3']].quantile(percentile / 100)
        cuts[percentile] = tuple(float(cutoff[k]) for k in ['Day_RH', 'CO3'])
        for stage, frame in [('训练期', train), ('留出期', test)]:
            for season in GROUPS:
                part = frame if season == '全部' else frame[frame.get_season.eq(season)]
                high_rh = part.Day_RH.gt(cutoff.Day_RH)
                high_o3 = part.CO3.gt(cutoff.CO3)
                both = part[high_rh & high_o3]
                rows.append({'percentile': percentile, 'stage': stage, 'season': season,
                             'rh_cut': cutoff.Day_RH, 'o3_cut': cutoff.CO3, 'records_total': len(part),
                             'rh_high_records': int(high_rh.sum()), 'o3_high_records': int(high_o3.sum()),
                             'both_records': len(both), 'both_dates': both.Date.nunique(),
                             'both_percent': 100 * len(both) / len(part),
                             'rank_correlation': part.Day_RH.rank().corr(part.CO3.rank())})
    return pd.DataFrame(rows), cuts


def calculate(model_dir, earlier, out, source_override):
    no_time = out / '无时间特征对照'
    train, test, features, ordinary, scores, training, box = input_frames(model_dir, earlier, no_time, source_override)
    rh_cuts, o3_cuts = [np.asarray(box['cuts'][key]) for key in ['Day_RH', 'CO3']]
    full_ranks = rank_bootstrap(test, ordinary, block_days=BLOCK_DAYS, repeats=REPEATS).assign(feature_set='全部输入')
    common_ranks = rank_bootstrap(test, {model: frame[SHARED] for model, frame in ordinary.items()},
                                  block_days=BLOCK_DAYS, repeats=REPEATS).assign(feature_set='共同气象与臭氧')
    ranks = pd.concat([full_ranks, common_ranks], ignore_index=True)
    _, directions = summarize_features(test, features, ordinary, {name: np.asarray(cut) for name, cut in box['cuts'].items()})
    grid = test.assign(rh_bin=1 + bins(test.Day_RH, rh_cuts), o3_bin=1 + bins(test.CO3, o3_cuts))
    cells = paired_cell_bootstrap(grid, PAIR, block_days=BLOCK_DAYS, repeats=REPEATS)
    cells['shown'] = cells.n_station_days.ge(MIN_RECORDS) & cells.n_dates.ge(MIN_DATES)
    cells['rh_range'] = cells.rh_bin.map(dict(enumerate(labels(rh_cuts, 2), start=1)))
    cells['o3_range'] = cells.o3_bin.map(dict(enumerate(labels(o3_cuts, 0), start=1)))
    support, cuts = descriptive_support(train, test)
    joint = []
    for level, (rh, o3) in cuts.items():
        region = test.assign(rh_bin=1 + test.Day_RH.gt(rh).astype(int), o3_bin=1 + test.CO3.gt(o3).astype(int))
        stats = paired_cell_bootstrap(region, PAIR, block_days=BLOCK_DAYS, repeats=REPEATS)
        both = stats[stats.rh_bin.eq(2) & stats.o3_bin.eq(2)].copy()
        both['percentile'] = level
        both['shown'] = both.n_station_days.ge(MIN_RECORDS) & both.n_dates.ge(MIN_DATES)
        joint.append(both)
    joint = pd.concat(joint, ignore_index=True)
    for model in MODELS:
        pooled = cells[cells.model.eq(model) & cells.season.eq('全部')]
        assert pooled.n_station_days.sum() == len(test)
        assert len(pooled) == 25

    overall = pd.DataFrame([
        {'model': model, 'n': len(test), 'mean_pair_SHAP': test[column].mean(),
         'mean_abs_pair_SHAP': test[column].abs().mean(), 'positive_share': test[column].gt(0).mean()}
        for model, column in PAIR.items()
    ])
    for filename, frame in [
        ('模型留出表现.csv', scores), ('SHAP排序与日期块区间.csv', ranks),
        ('湿度风速臭氧分季高低组归因.csv', directions),
        ('共同网格交互及日期块区间.csv', cells), ('双高阈值样本支持.csv', support),
        ('双高阈值配对交互.csv', joint), ('交互总体摘要.csv', overall),
    ]:
        save_csv(frame, out / filename)
    info = {'source_sha256': training['source_sha256'], 'test_start': training['test_start'],
            'test_end': training['test_end'], 'test_records': len(test), 'test_dates': test.Date.nunique(),
            'test_sites': test.Site.nunique(), 'models': list(MODELS), 'shared_features': SHARED,
            'rh_cutpoints': rh_cuts.tolist(), 'o3_cutpoints': o3_cuts.tolist(),
            'double_high_training_percentiles': LEVELS, 'grid_min_records': MIN_RECORDS, 'grid_min_dates': MIN_DATES,
            'bootstrap_days': BLOCK_DAYS, 'bootstrap_draws': REPEATS,
            'earlier_training_metadata_sha256': hashlib.sha256((model_dir / '建模元数据.json').read_bytes()).hexdigest()}
    (out / '完善分析元数据.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return test, features, ordinary, scores, ranks, directions, cells, support, joint, overall, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--prior-shap-dir', type=Path, default=EARLIER_SHAP)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    calculate(args.model_dir, args.prior_shap_dir, args.out, args.source)
    print('REFINED_SHAP_STATS_COMPLETE', args.out, flush=True)
