"""Direct, chronologically validated classification of same-site joint high days."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import train_changsha_weather_optimization_v3 as weather
from evaluate_changsha_joint_high_v3 import MODELS as CONTINUOUS, QUANTILES, STRATA
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE = weather.OUT.parent
OUT = BASE / '同站双高直接分类_v3'
REF = BASE / '同站同日双高评价_v3'
TARGETS = ['CPM', 'CO3']
YEARS = tuple(range(2018, 2025))
KEYS = weather.KEYS
THREADS = 4
DEPTHS = (2, 4)
ROUNDS = (64, 256)
CS = (.01, .1, 1.)
XGB_PARAMS = {'objective': 'binary:logistic', 'eta': .05, 'tree_method': 'hist',
              'min_child_weight': 8, 'lambda': 4, 'seed': weather.SEED, 'nthread': THREADS}
METHODS = ['xgb', 'logistic', 'train_rate']
METHOD_LABELS = {'xgb': 'XGBoost分类', 'logistic': '同输入逻辑回归',
                 'train_rate': '历史站点季节比例', **CONTINUOUS}
PROTOCOL = OUT / '直接分类预冻结协议.json'
DONE = OUT / '直接分类计算元数据.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save_json(path, obj):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_csv(path, frame):
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.12g')


def check_inputs():
    producer_path = weather.OUT / '运行协议.json'
    reference_path = REF / '双高评价元数据.json'
    producer = read_json(producer_path)
    reference = read_json(reference_path)
    assert reference['status'] == 'complete' and reference['common_keys'] == 24974
    assert sha(weather.SOURCE) == producer['source_sha256'] == reference['source_sha256']
    assert sha(weather.__file__) == producer['script_sha256_at_start']
    for name in ['全部同键双高判定.csv', '训练期站点季节双目标分位数.csv']:
        assert sha(REF / name) == reference['output_sha256'][name]
    data, features, _, _, keys = weather.prepare()
    assert len(data) == 35646 and features.shape == (35646, 49) and len(keys) == 24974
    assert not any(any(s in c for s in ('CPM', 'CO3', 'CNO2', 'CCO', 'CSO2', 'state_')) for c in features)
    digest = hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest()
    assert digest == producer['feature_matrix_sha256']
    common = pd.read_csv(REF / '全部同键双高判定.csv', parse_dates=['Date'], float_precision='round_trip')
    pd.testing.assert_frame_equal(common[KEYS], keys[KEYS], check_dtype=False)
    threshold_ref = pd.read_csv(REF / '训练期站点季节双目标分位数.csv')
    return data, features, common, threshold_ref, producer, producer_path, reference_path


def protocol_for(features, producer, producer_path, reference_path):
    return {
        'design': 'post-hoc supplementary direct classification on existing retrospective years',
        'source_sha256': sha(weather.SOURCE), 'source_rows': 35646,
        'feature_matrix_sha256': producer['feature_matrix_sha256'],
        'feature_names': list(features), 'base_weather_protocol_sha256': sha(producer_path),
        'baseline_joint_metadata_sha256': sha(reference_path), 'script_sha256': sha(__file__),
        'quantiles': QUANTILES, 'outer_years': YEARS,
        'date_order': 'outer [March1, next March1); inner validation years outer-2 and outer-1; train strictly before each respective validation year',
        'label': 'both observed concentrations >= their individual site-season training-window quantiles (linear interpolation); separate fits P75/P90',
        'prevalence_preserved': True, 'class_weight_or_sampling': False,
        'xgb': {'params': XGB_PARAMS, 'depths': DEPTHS, 'candidate_rounds': ROUNDS,
                'inner_schedule': 'one model per depth to max rounds, predict each fixed candidate iteration range'},
        'logistic': {'C_values': CS, 'solver': 'lbfgs', 'max_iter': 2000, 'tolerance': 1e-6,
                     'preprocessing': 'training-fitted median imputation, standardization'},
        'selection': 'pooled two inner validation years AP, stable candidate order for exact ties, separately per family',
        'probability_cut': 'maximum F1 over pooled two inner predictions for selected family/candidate; choose largest threshold if tied',
        'reference': 'site-season empirical joint rate, based on each window training labels; same inner-only maximum-F1 threshold procedure',
        'continuous_comparison': 'same stored old/global/season concentrations and outer labels; score for AP is min of predicted pollutant/its own positive threshold; >=1 is original decision; no probability or Brier',
        'metrics': ['AP', 'Brier', 'F1', 'precision', 'recall', 'TP', 'FP', 'TN', 'FN'],
        'support': 'report denominators and dates of positives; AP/recall undefined with zero observed positives; flag fewer than ten observed positives or positive dates',
        'classification_drives_case_reselection': False,
    }


def define_window(data, year, label):
    start, end = pd.Timestamp(year, 3, 1), pd.Timestamp(year + 1, 3, 1)
    train_ids = np.flatnonzero(data.Date.lt(start))
    valid_ids = np.flatnonzero(data.Date.ge(start) & data.Date.lt(end))
    assert train_ids.size and valid_ids.size
    train = data.iloc[train_ids]
    valid = data.iloc[valid_ids]
    assert train.Date.max() < valid.Date.min()
    groups = train.groupby(STRATA, sort=True, observed=True)
    thresholds = groups[TARGETS].quantile(QUANTILES[label], interpolation='linear')
    assert len(thresholds) == 40 and (thresholds > 0).all().all()
    thresholds = thresholds.rename(columns={t: f'threshold_{t}' for t in TARGETS})
    thresholds['training_n'] = groups.size()
    thresholds['training_first'] = groups.Date.min()
    thresholds['training_last'] = groups.Date.max()

    def align(frame):
        return thresholds.reindex(pd.MultiIndex.from_frame(frame[STRATA]))

    def flags(frame):
        limits = align(frame)[['threshold_CPM', 'threshold_CO3']].to_numpy()
        assert np.isfinite(limits).all()
        return (frame[TARGETS].to_numpy() >= limits).all(axis=1).astype(np.int8)

    y_train, y_valid = flags(train), flags(valid)
    assert 0 < y_train.sum() < len(y_train)
    train_flags = train[STRATA].assign(joint=y_train).groupby(STRATA, observed=True).joint
    thresholds['training_joint_high_n'] = train_flags.sum()
    thresholds['training_joint_high_rate'] = train_flags.mean()
    rate = align(valid).training_joint_high_rate.to_numpy()
    audit = thresholds.reset_index().assign(fit_validation_year=year, quantile=label,
                                             train_end_exclusive=start, eval_end_exclusive=end)
    return train_ids, valid_ids, y_train, y_valid, rate, audit


def xgb_design(features, train_ids, valid_ids, y_train):
    train = xgb.DMatrix(features.iloc[train_ids], label=y_train, nthread=THREADS)
    valid = xgb.DMatrix(features.iloc[valid_ids], nthread=THREADS)
    return train, valid


def logistic_fit(features, train_ids, valid_ids, y_train, c):
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                          LogisticRegression(C=c, solver='lbfgs', tol=1e-6, max_iter=2000))
    model.fit(features.iloc[train_ids], y_train)
    if model[-1].n_iter_.max() >= model[-1].max_iter:
        raise RuntimeError(f'Logistic regression did not converge for C={c}.')
    return model, model.predict_proba(features.iloc[valid_ids])[:, 1]


def inner_predictions(features, window):
    train_ids, valid_ids, y_train, y_valid, rate, _ = window
    train, valid = xgb_design(features, train_ids, valid_ids, y_train)
    predictions = {'xgb': {}, 'logistic': {}, 'train_rate': {'site-season': rate}}
    for depth in DEPTHS:
        model = xgb.train({**XGB_PARAMS, 'max_depth': depth}, train, num_boost_round=max(ROUNDS))
        for rounds in ROUNDS:
            predictions['xgb'][(depth, rounds)] = model.predict(valid, iteration_range=(0, rounds))
    for c in CS:
        _, predictions['logistic'][c] = logistic_fit(features, train_ids, valid_ids, y_train, c)
    return y_valid, predictions


def select_inner(first, second, year, label):
    y = np.concatenate([first[0], second[0]])
    assert 0 < y.sum() < len(y)
    candidates, choices = [], {}
    for family in METHODS:
        family_ap = {}
        for candidate, one in first[1][family].items():
            two = second[1][family][candidate]
            scores = np.concatenate([one, two])
            ap = float(average_precision_score(y, scores))
            family_ap[candidate] = (ap, scores)
            candidates.append({'outer_year': year, 'quantile': label, 'model': family,
                               'candidate': str(candidate), 'inner_AP_pooled': ap,
                               'inner1_AP': float(average_precision_score(first[0], one)) if first[0].sum() else np.nan,
                               'inner2_AP': float(average_precision_score(second[0], two)) if second[0].sum() else np.nan,
                               'inner1_positives': int(first[0].sum()), 'inner2_positives': int(second[0].sum())})
        winner, (ap, scores) = max(family_ap.items(), key=lambda kv: kv[1][0])
        precision, recall, cuts = precision_recall_curve(y, scores)
        p, r = precision[:-1], recall[:-1]
        f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
        index = np.flatnonzero(f1 == f1.max())[-1]
        choices[family] = (winner, float(cuts[index]), ap, float(f1[index]))
    return choices, candidates


def outer_predictions(data, features, common, year, label, window, choices, model_files):
    train_ids, valid_ids, y_train, y_valid, rate, audit = window
    rows = common.loc[common.outer_year.eq(year)].reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[KEYS], data.iloc[valid_ids][KEYS].reset_index(drop=True), check_dtype=False)
    np.testing.assert_array_equal(y_valid.astype(bool), rows[f'{label}_observed_joint'])
    lookup = audit.set_index(STRATA).reindex(pd.MultiIndex.from_frame(rows[STRATA]))
    for target in TARGETS:
        np.testing.assert_allclose(lookup[f'threshold_{target}'], rows[f'{label}_threshold_{target}'], rtol=0, atol=1e-8)
    np.testing.assert_allclose(rate, rows[f'{label}_training_joint_rate'], rtol=0, atol=1e-11)

    folder = OUT / '保存外测模型' / label / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    train, valid = xgb_design(features, train_ids, valid_ids, y_train)
    depth, rounds = choices['xgb'][0]
    model = xgb.train({**XGB_PARAMS, 'max_depth': depth}, train, num_boost_round=rounds)
    prob = {'xgb': model.predict(valid).astype(float), 'train_rate': rate}
    tree_path = folder / 'XGBoost.ubj'
    model.save_model(tree_path)
    replay = xgb.Booster(params={'nthread': THREADS}, model_file=tree_path)
    np.testing.assert_array_equal(replay.predict(valid), prob['xgb'])
    logistic, prob['logistic'] = logistic_fit(features, train_ids, valid_ids, y_train, choices['logistic'][0])
    linear_path = folder / 'Logistic.joblib'
    joblib.dump(logistic, linear_path)
    np.testing.assert_array_equal(joblib.load(linear_path).predict_proba(features.iloc[valid_ids])[:, 1], prob['logistic'])
    model_files.extend([tree_path, linear_path])

    columns = [*KEYS, 'outer_year', 'get_season', 'Regime_code', *TARGETS,
               f'{label}_threshold_CPM', f'{label}_threshold_CO3']
    output = rows[columns].copy().assign(quantile=label, observed_joint=y_valid)
    output = output.rename(columns={f'{label}_threshold_{t}': f'threshold_{t}' for t in TARGETS})
    params = []
    for family in METHODS:
        candidate, threshold, ap, f1 = choices[family]
        output[f'{family}_probability'] = prob[family]
        output[f'{family}_decision'] = prob[family] >= threshold
        params.append({'outer_year': year, 'quantile': label, 'model': family, 'candidate': str(candidate),
                       'inner_AP': ap, 'inner_max_F1': f1, 'probability_cut': threshold,
                       'n_train': len(train_ids), 'n_test': len(valid_ids), 'train_positives': int(y_train.sum()),
                       'test_positives': int(y_valid.sum()), 'train_last': data.Date.iloc[train_ids].max(),
                       'test_first': data.Date.iloc[valid_ids].min(),
                       'tree_depth': depth if family == 'xgb' else np.nan, 'rounds': rounds if family == 'xgb' else np.nan,
                       'logistic_C': candidate if family == 'logistic' else np.nan})
    for family in CONTINUOUS:
        scores = np.minimum(rows[f'CPM_{family}'] / output.threshold_CPM,
                            rows[f'CO3_{family}'] / output.threshold_CO3)
        output[f'{family}_score'] = scores
        decision = rows[f'{label}_{family}_joint'].to_numpy(dtype=bool)
        np.testing.assert_array_equal(scores >= 1, decision)
        output[f'{family}_decision'] = decision
    return output, params


def evaluate(predictions):
    result = []
    for label, frame in predictions.groupby('quantile', sort=False):
        contexts = [('全年', '全部', frame)]
        contexts.extend(('季节', s, frame.loc[frame.get_season.eq(s)]) for s in weather.SEASONS)
        contexts.extend(('研究年', str(y), frame.loc[frame.outer_year.eq(y)]) for y in YEARS)
        for scope, group, rows in contexts:
            observed = rows.observed_joint.to_numpy(bool)
            positive = int(observed.sum())
            positive_dates = rows.Date[observed].nunique()
            for method in [*METHODS, *CONTINUOUS]:
                score = rows[f'{method}_probability' if method in METHODS else f'{method}_score'].to_numpy()
                decision = rows[f'{method}_decision'].to_numpy(bool)
                assert np.isfinite(score).all()
                if method in METHODS:
                    assert ((0 <= score) & (score <= 1)).all()
                tp, fp = int((decision & observed).sum()), int((decision & ~observed).sum())
                fn, tn = int((~decision & observed).sum()), int((~decision & ~observed).sum())
                assert tp + fp + fn + tn == len(rows) and tp + fn == positive
                result.append({'quantile': label, 'scope': scope, 'group': group, 'model': method,
                               'n_station_days': len(rows), 'n_dates': rows.Date.nunique(),
                               'observed_positive': positive, 'positive_dates': positive_dates,
                               'support': 'sparse' if min(positive, positive_dates) < 10 else 'available',
                               'prevalence': positive / len(rows), 'predicted_positive': tp + fp,
                               'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                               'AP': float(average_precision_score(observed, score)) if positive else np.nan,
                               'Brier': float(np.mean((score - observed) ** 2)) if method in METHODS else np.nan,
                               'precision': tp / (tp + fp) if tp + fp else np.nan,
                               'recall': tp / positive if positive else np.nan,
                               'F1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan})
    table = pd.DataFrame(result)
    assert len(table) == 144
    return table


def report(scores, audit):
    lines = ['# 长沙同站同日相对双高的直接分类', '',
             '每个门槛使用全部24,974条共同时间外站点日。以各验证年开始前的同站、同季观测，分别计算两种污染物的分位数。两种浓度同时达到门槛记为双高。',
             f'每个拟合时间窗的站点季节分组有{audit.training_n.min()}至{audit.training_n.max()}条历史记录。用过去两年验证预测选择候选和概率阈值，外测年份保留原发生率。', '',
             '|门槛|方法|观测双高|预测双高|命中|AP|Brier|精确率|召回率|F1|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):
        return f'{x:.3f}' if pd.notna(x) else 'NA'
    for row in scores[scores.scope.eq('全年')].itertuples():
        lines.append(f'|{row.quantile}|{METHOD_LABELS[row.model]}|{row.observed_positive}|{row.predicted_positive}|{row.TP}|'
                     f'{fmt(row.AP)}|{fmt(row.Brier)}|{fmt(row.precision)}|{fmt(row.recall)}|{fmt(row.F1)}|')
    lines += ['', '连续模型的AP使用两个浓度预测与各自门槛之比中的较小值排序。其决策与原连续浓度双高判定一致。',
              '分层表同时列出全年、四季和七个研究年。少于10条阳性或10个阳性日期的分组标为稀疏，未定义的指标记为NA。',
              '本实验是在已有年份上补做的直接检测。概率与分类指标用于评价事件识别，原观测个例和机制分析沿用各自的规则。', '']
    return '\n'.join(lines)


def run(freeze_only):
    started = perf_counter()
    data, features, common, threshold_ref, producer, producer_path, reference_path = check_inputs()
    protocol = protocol_for(features, producer, producer_path, reference_path)
    OUT.mkdir(parents=True, exist_ok=True)
    if PROTOCOL.exists():
        assert read_json(PROTOCOL) == json.loads(json.dumps(protocol)), 'Frozen protocol differs.'
    else:
        save_json(PROTOCOL, protocol)
    print('JOINT_CLASSIFICATION_PROTOCOL_FROZEN', sha(PROTOCOL), flush=True)
    if freeze_only:
        return
    assert not DONE.exists(), 'Final experiment already completed.'
    audited, candidates, predictions, chosen, model_files = [], [], [], [], []
    for label in QUANTILES:
        windows = {year: define_window(data, year, label) for year in range(2016, 2025)}
        for year, window in windows.items():
            cut = window[-1]
            if year in YEARS:
                expected = threshold_ref[threshold_ref.outer_year.eq(year) & threshold_ref['quantile'].eq(label)]
                pd.testing.assert_frame_equal(cut[STRATA], expected[STRATA].reset_index(drop=True), check_dtype=False)
                np.testing.assert_allclose(cut[['threshold_CPM', 'threshold_CO3']], expected[['threshold_CPM', 'threshold_CO3']], rtol=0, atol=1e-8)
            audited.append(cut)
        inner = {}
        for year in YEARS:
            for inner_year in (year - 2, year - 1):
                if inner_year not in inner:
                    inner[inner_year] = inner_predictions(features, windows[inner_year])
            choices, grid = select_inner(inner[year - 2], inner[year - 1], year, label)
            outer, params = outer_predictions(data, features, common, year, label, windows[year], choices, model_files)
            candidates.extend(grid)
            predictions.append(outer)
            chosen.extend(params)
            print('JOINT_CLASSIFICATION_OUTER_COMPLETE', label, year, 'observed', int(outer.observed_joint.sum()),
                  'xgb TP', int((outer.observed_joint.astype(bool) & outer.xgb_decision).sum()), flush=True)
    all_rows = pd.concat(predictions, ignore_index=True).sort_values(['quantile', 'Date', 'Site'], kind='stable')
    assert len(all_rows) == 49948 and not all_rows.duplicated(['quantile', *KEYS]).any()
    for _, rows in all_rows.groupby('quantile'):
        pd.testing.assert_frame_equal(rows[KEYS].reset_index(drop=True), common[KEYS], check_dtype=False)
    scores = evaluate(all_rows)
    audit = pd.concat(audited, ignore_index=True)
    outputs = {
        '直接分类同键逐站日预测.csv': all_rows, '分类全分层评分.csv': scores,
        '各外折参数与内层操作阈值.csv': pd.DataFrame(chosen),
        '内层候选验证分数.csv': pd.DataFrame(candidates), '各内外验证窗训练分位与标签支持.csv': audit,
    }
    for name, frame in outputs.items():
        save_csv(OUT / name, frame)
    note = OUT / '长沙直接双高分类结果.md'
    note.write_text(report(scores, audit), encoding='utf-8')
    paths = [OUT / name for name in outputs] + [note, *model_files]
    save_json(DONE, {'status': 'complete', 'protocol_sha256': sha(PROTOCOL), 'source_sha256': sha(weather.SOURCE),
                     'outer_folds': 14, 'common_keys_each_quantile': 24974, 'all_source_rows': len(data),
                     'actual_fit_calls': {'inner_xgb': 32, 'inner_logistic': 48, 'outer_xgb': 14, 'outer_logistic': 14},
                     'chronology_and_saved_model_replay_pass': True, 'source_and_outer_label_match_pass': True,
                     'elapsed_seconds': perf_counter() - started,
                     'output_sha256': {p.relative_to(OUT).as_posix(): sha(p) for p in paths}})
    print('JOINT_DIRECT_CLASSIFICATION_COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-only', action='store_true', help='Write the method and input commitments without fitting models.')
    run(parser.parse_args().freeze_only)
