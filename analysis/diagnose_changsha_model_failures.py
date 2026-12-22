"""Audit strict OOF failures and compare fixed-model interpolation/extrapolation splits."""

import argparse
import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import (
    ROOT, SOURCE, OUT as ORIGINAL, design_matrix, load_records, write_csv,
)
from validate_changsha_models_extended import MODELS, OUT as VALIDATION, contexts, metrics, period

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs' / 'changsha_model_improvement_20261108' / '缺陷诊断'
FLAGS = ROOT / 'outputs/changsha_episode_analysis_20261108/质控/需核查的原始站点记录.csv'
KEYS = ['source_excel_row', 'Date', 'Site']
SHIFT_COLUMNS = ['CPM', 'CO3', 'Day_RH', 'Wind_speed', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Day_SLP']
SPLIT_SEEDS = [20261106, 20261107, 20261108]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scores(part, model):
    truth = part.CPM.to_numpy(dtype=float)
    prediction = part['pred_' + model].to_numpy(dtype=float)
    residual = prediction - truth
    truth_sd, prediction_sd = truth.std(), prediction.std()
    return {
        'model': model, 'n_records': len(part), 'n_dates': part.Date.nunique(),
        'n_sites': part.Site.nunique(), **metrics(truth, prediction),
        'truth_mean': truth.mean(), 'truth_median': np.median(truth),
        'prediction_mean': prediction.mean(), 'prediction_median': np.median(prediction),
        'truth_sd': truth_sd, 'prediction_sd': prediction_sd,
        'prediction_to_truth_sd_ratio': prediction_sd / truth_sd if truth_sd > 0 else np.nan,
        'residual_P05': np.quantile(residual, .05), 'residual_median': np.median(residual),
        'residual_P95': np.quantile(residual, .95),
        'underprediction_fraction': np.mean(residual < 0),
    }


def fold_references(data, oof):
    annotated = oof.copy()
    shifts = []
    for year, test in oof.groupby('outer_year', sort=True):
        start, _ = period(year)
        training = data.loc[data.Date.lt(start)]
        recent = training.loc[training.Date.ge(start - pd.DateOffset(years=1))]
        q75, q90 = training.CPM.quantile([.75, .90])
        mask = annotated.outer_year.eq(year)
        annotated.loc[mask, 'CPM_train_P75'] = q75
        annotated.loc[mask, 'CPM_train_P90'] = q90
        annotated.loc[mask, 'elapsed_train_max'] = (
            training.Date.max() - data.Date.min()
        ).days / 365.25
        for season, group in test.groupby('get_season', sort=False):
            reference = training.loc[training.get_season.eq(season)]
            a, b = reference.CPM.quantile([.75, .90])
            select = mask & annotated.get_season.eq(season)
            annotated.loc[select, 'CPM_train_season_P75'] = a
            annotated.loc[select, 'CPM_train_season_P90'] = b
        for season in ['全部', '春季', '夏季', '秋季', '冬季']:
            train_part = training if season == '全部' else training.loc[training.get_season.eq(season)]
            test_part = test if season == '全部' else test.loc[test.get_season.eq(season)]
            last_part = recent if season == '全部' else recent.loc[recent.get_season.eq(season)]
            for column in SHIFT_COLUMNS:
                a, b = train_part[column], test_part[column]
                shifts.append({
                    'outer_year': int(year), 'season': season, 'variable': column,
                    'n_train': len(a), 'n_test': len(b), 'train_first': train_part.Date.min(),
                    'train_last': train_part.Date.max(), 'test_first': test_part.Date.min(),
                    'test_last': test_part.Date.max(), 'train_mean': a.mean(), 'test_mean': b.mean(),
                    'test_minus_train_mean': b.mean() - a.mean(),
                    'train_recent_year_mean': last_part[column].mean(),
                    'train_median': a.median(), 'test_median': b.median(),
                    'train_P75': a.quantile(.75), 'train_P90': a.quantile(.9),
                    'train_min': a.min(), 'train_max': a.max(), 'test_min': b.min(), 'test_max': b.max(),
                    'test_below_train_range_fraction': b.lt(a.min()).mean(),
                    'test_above_train_range_fraction': b.gt(a.max()).mean(),
                })
    annotated['elapsed_years'] = (annotated.Date - data.Date.min()).dt.days / 365.25
    annotated['forecast_lead_days'] = (
        annotated.Date - pd.to_datetime(annotated.outer_year.astype(str) + '-03-01')
    ).dt.days
    for suffix, prefix in [('global', 'CPM_train'), ('season', 'CPM_train_season')]:
        annotated['concentration_band_' + suffix] = np.select([
            annotated.CPM.lt(annotated[prefix + '_P75']),
            annotated.CPM.lt(annotated[prefix + '_P90']),
        ], ['below_train_P75', 'train_P75_to_P90'], default='at_or_above_train_P90')
    for model in MODELS:
        annotated['residual_' + model] = annotated['pred_' + model] - annotated.CPM
    return annotated, pd.DataFrame(shifts)


def subgroup_scores(oof):
    ordinary, tails = [], []
    for identity, group in contexts(oof, include_sites=True):
        ordinary.extend({**identity, **scores(group, model)} for model in MODELS)
        for reference in ['global', 'season']:
            for band, part in group.groupby('concentration_band_' + reference, sort=True):
                tails.extend({
                    **identity, 'concentration_reference': 'fold_training_' + reference,
                    'concentration_band': band, **scores(part, model)
                } for model in MODELS)
    return pd.DataFrame(ordinary), pd.DataFrame(tails)


def residual_time_tables(oof):
    monthly, trends = [], []
    for month, part in oof.groupby(oof.Date.dt.to_period('M'), sort=True):
        for model in MODELS:
            monthly.append({'month': str(month), 'outer_year': int(part.outer_year.iloc[0]),
                            'season': part.get_season.iloc[0], **scores(part, model)})
    daily = oof.groupby('Date', sort=True).agg(
        outer_year=('outer_year', 'first'), n_sites=('Site', 'nunique'),
        season=('get_season', 'first'), truth_mean=('CPM', 'mean'),
        truth_median=('CPM', 'median'), forecast_lead_days=('forecast_lead_days', 'first')
    )
    for model in MODELS:
        daily['pred_mean_' + model] = oof.groupby('Date')['pred_' + model].mean()
        daily['residual_mean_' + model] = oof.groupby('Date')['residual_' + model].mean()
    for year, part in daily.groupby('outer_year'):
        x = part.forecast_lead_days.to_numpy(dtype=float)
        for model in MODELS:
            y = part['residual_mean_' + model].to_numpy()
            slope = np.polyfit(x - x.mean(), y, 1)[0]
            trends.append({
                'outer_year': int(year), 'model': model, 'n_dates': len(part),
                'daily_equal_weight_bias': y.mean(),
                'residual_slope_per_365_days': slope * 365,
                'residual_time_correlation': np.corrcoef(x, y)[0, 1],
                'interpretation': 'Within-fold descriptive time association, including season changes.',
            })
    return pd.DataFrame(monthly), daily.reset_index(), pd.DataFrame(trends)


def time_feature_plateaus(data, oof, design, specs, threads):
    records = []
    model_dir = VALIDATION / 'OOF解释' / '模型'
    for year, test in oof.groupby('outer_year', sort=True):
        train = data.loc[data.Date.lt(period(year)[0])]
        maximum = design.loc[train.index, 'elapsed_years'].max()
        test_index = data.index[data.source_excel_row.isin(test.source_excel_row)]
        for name in ['weather_o3', 'gases_o3']:
            path = model_dir / f'{name}_{int(year)}.ubj'
            model = xgb.Booster()
            model.load_model(path)
            model.set_param({'nthread': threads, 'device': 'cpu'})
            columns = specs[name]
            if model.feature_names != columns:
                raise ValueError('Archived OOF model feature order differs')
            x = design.loc[test_index, columns].copy()
            predicted = model.predict(xgb.DMatrix(x, nthread=threads))
            np.testing.assert_allclose(predicted, test['pred_' + name], rtol=0, atol=.001)
            clipped = x.copy()
            clipped['elapsed_years'] = maximum
            distant = x.copy()
            distant['elapsed_years'] += 5
            at_boundary = model.predict(xgb.DMatrix(clipped, nthread=threads))
            far_future = model.predict(xgb.DMatrix(distant, nthread=threads))
            trees = model.trees_to_dataframe()
            splits = trees.loc[trees.Feature.eq('elapsed_years'), 'Split']
            records.append({
                'outer_year': int(year), 'model': name, 'model_sha256': digest(path),
                'n_test': len(test), 'rounds': model.num_boosted_rounds(),
                'elapsed_train_max': maximum, 'elapsed_test_min': x.elapsed_years.min(),
                'elapsed_test_max': x.elapsed_years.max(),
                'test_time_above_train_range_fraction': x.elapsed_years.gt(maximum).mean(),
                'time_split_nodes': len(splits),
                'last_time_split': splits.max() if len(splits) else np.nan,
                'max_prediction_change_clamp_to_train_end': np.abs(predicted - at_boundary).max(),
                'max_prediction_change_plus_five_years': np.abs(predicted - far_future).max(),
                'OOF_prediction_replay_max_error': np.abs(predicted - test['pred_' + name]).max(),
                'interpretation': 'Other inputs fixed while only elapsed_years is changed.',
            })
    return pd.DataFrame(records)


def split_comparisons(data, design, specs, original, flags, threads):
    params = {
        **original['models']['weather_o3']['parameters'],
        'max_depth': 3, 'eta': .035, 'min_child_weight': 12, 'lambda': 2.,
        'nthread': threads, 'device': 'cpu',
    }
    rounds = 516
    weather = [column for column in data if column.startswith('Day_')]
    context = pd.util.hash_pandas_object(data[['Date', *weather]], index=False).to_numpy()
    dates = np.sort(data.Date.unique())
    partitions = []
    for seed in SPLIT_SEEDS:
        rng = np.random.default_rng(seed)
        selected = rng.permutation(len(data))[:int(np.ceil(len(data) * .2))]
        mask = np.zeros(len(data), dtype=bool)
        mask[selected] = True
        partitions.append(('random_row', seed, mask))
        rng = np.random.default_rng(seed)
        test_dates = dates[rng.permutation(len(dates))[:int(np.ceil(len(dates) * .2))]]
        partitions.append(('random_date', seed, data.Date.isin(test_dates).to_numpy()))
    partitions.append(('time_last_two_years', None, data.Date.ge('2023-03-01').to_numpy()))
    scores_rows, prediction_rows, partition_meta = [], [], []
    flagged = data.source_excel_row.isin(flags.source_excel_row).to_numpy()
    for kind, seed, test in partitions:
        train = ~test
        train_dates = pd.DatetimeIndex(data.loc[train, 'Date'].unique())
        test_dates = pd.DatetimeIndex(data.loc[test, 'Date'].unique())
        overlap = train_dates.intersection(test_dates)
        if kind == 'random_date' and len(overlap):
            raise ValueError('Date-group random split puts one date on both sides')
        within = data.loc[test, 'Date'].between(train_dates.min(), train_dates.max()).to_numpy()
        date_in_train = data.loc[test, 'Date'].isin(train_dates).to_numpy()
        weather_in_train = np.isin(context[test], context[train])
        identity = {
            'split': kind, 'split_seed': seed, 'n_train': int(train.sum()), 'n_test': int(test.sum()),
            'train_dates': len(train_dates), 'test_dates': len(test_dates),
            'date_intersection': len(overlap), 'test_rows_same_date_in_train_fraction': date_in_train.mean(),
            'test_rows_same_date_weather_context_in_train_fraction': weather_in_train.mean(),
            'test_within_training_date_range_fraction': within.mean(),
            'test_after_training_last_date_fraction': data.loc[test, 'Date'].gt(train_dates.max()).mean(),
            'train_first': train_dates.min(), 'train_last': train_dates.max(),
            'test_first': test_dates.min(), 'test_last': test_dates.max(),
            'source_flags_train': int(flagged[train].sum()), 'source_flags_test': int(flagged[test].sum()),
            'role': '固定配置诊断参考，插值或未来外推任务取决于切分方式',
        }
        partition_meta.append({
            **identity, 'test_source_rows_sha256': hashlib.sha256(
                data.loc[test, 'source_excel_row'].to_numpy(dtype=np.int64).tobytes()
            ).hexdigest(), 'all_rows_assigned_once': bool(np.all(train ^ test)),
        })
        for name in ['weather_o3', 'gases_o3']:
            columns = specs[name]
            training = xgb.DMatrix(design.loc[train, columns], label=data.loc[train, 'CPM'], nthread=threads)
            model = xgb.train(params, training, num_boost_round=rounds)
            fitted = model.predict(xgb.DMatrix(design.loc[test, columns], nthread=threads))
            part = data.loc[test].copy()
            part['pred_' + name] = fitted
            scores_rows.append({**identity, **scores(part, name), 'feature_count': len(columns), 'rounds': rounds})
            prediction = part[KEYS + ['get_season', 'custom_year', 'CPM', 'CO3']].copy()
            prediction['split'] = kind
            prediction['split_seed'] = seed
            prediction['model'] = name
            prediction['prediction'] = fitted
            prediction['residual'] = fitted - prediction.CPM
            prediction['source_flag'] = flagged[test]
            prediction['date_in_training'] = date_in_train
            prediction['within_training_date_range'] = within
            prediction['same_date_weather_context_in_training'] = weather_in_train
            prediction_rows.append(prediction)
            print('SPLIT_DIAGNOSTIC', kind, seed, name, scores_rows[-1]['RMSE'], scores_rows[-1]['R2'], flush=True)
    return pd.DataFrame(scores_rows), pd.concat(prediction_rows, ignore_index=True), {
        'parameters': params, 'rounds': rounds, 'partitions': partition_meta,
        'fixed_configuration_selected_before_diagnostics': True,
        'same_date_weather_context': 'Date and all original Day_* weather values. Site indicators and ozone may differ.',
        'purpose': 'Describe scores under interpolation and future extrapolation tasks and differing target distributions.',
    }


def write_notes(out, ordinary, tails, shifts, plateaus, split):
    overall = ordinary.loc[ordinary.scope.eq('pooled') & ordinary.group_type.eq('overall')]
    years = ordinary.loc[ordinary.scope.eq('annual') & ordinary.group_type.eq('overall') & ordinary.model.eq('weather_o3')]
    tail = tails.loc[
        tails.scope.eq('annual') & tails.group_type.eq('overall') & tails.model.eq('weather_o3')
        & tails.concentration_reference.eq('fold_training_global')
        & tails.concentration_band.eq('at_or_above_train_P90')
    ]
    sentences = [
        '现有严格年度 OOF 的缺陷诊断，偏差定义为预测减观测。所有阈值来自各外折的训练历史。',
        '主模型 weather_o3 的逐研究年偏差为' + '、'.join(
            f'{row.outer_year}年 {row.bias:+.2f}' for row in years.itertuples()
        ) + '。',
        f'训练期P90以上PM记录在全部外折均被低估，主模型偏差范围为{tail.bias.min():.2f}至{tail.bias.max():.2f}。'
        '低浓度段和高浓度尾部需分别评估，整体正偏差可以与尾部低估同时存在。',
        '训练目标分布漂移表同时给出全训练历史、最近一年和外折观测。年份偏差还叠加季节差异与各折树数差异。'
        '短轮数的外折可能压缩预测振幅，现有表提供预测和观测标准差之比供核查。',
        f'14个已存外折模型把elapsed_years钳制到训练末日，最大预测变化为'
        f'{plateaus.max_prediction_change_clamp_to_train_end.max():.6g}。'
        '这验证这些树在未来时间轴上的平坦延伸。时间趋势项不能单独延续训练末期之后的下降或上升趋势，'
        '但其他协变量仍可随未来气象和污染物变化。',
        '无日历模型沿用weather_o3的超参数及树数，且同时移除了季节周期和长期时间三个输入。'
        '它与主模型的差异混合了这些设定，不能单独归因于elapsed_years。',
        '同日九站共享气象输入。随机行测试中可出现同日的其他站点在训练侧，'
        '随机整日切分消除了同日交叉，但训练和测试仍覆盖相同历史年份。'
        '回顾插值与按时间外推具有不同任务和测试分布，分数应结合切分方式解释。',
        '固定模型切分对照保留全部原始行，统一深度3、学习率0.035、child12、lambda2和516轮，'
        '两种输入规格各执行三个随机行种子、三个整日随机种子及一次末两年切分，共14次拟合。',
    ]
    for name in ['weather_o3', 'gases_o3']:
        row = split.loc[split.model.eq(name) & split.split.eq('random_row')]
        date = split.loc[split.model.eq(name) & split.split.eq('random_date')]
        future = split.loc[split.model.eq(name) & split.split.eq('time_last_two_years')].iloc[0]
        sentences.append(
            f'{name}固定配置随机行R²为{row.R2.min():.3f}至{row.R2.max():.3f}，'
            f'随机整日为{date.R2.min():.3f}至{date.R2.max():.3f}，'
            f'末两年时间切分为{future.R2:.3f}。这些数字用于拆分条件诊断。'
        )
    sentences.append('本轮不按这些 OOF 或随机对照分数重新选择参数。结果量纲沿用原表 CPM，污染物统计时段和单位仍待确认。')
    (out / '缺陷诊断说明.md').write_text('\n\n'.join(sentences), encoding='utf-8')


def run(out, threads):
    out.mkdir(parents=True, exist_ok=True)
    meta_path = VALIDATION / '严格嵌套年度验证元数据.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    source = Path(meta['source'])
    if digest(source) != meta['source_sha256']:
        raise ValueError('Source hash differs from strict OOF metadata')
    data = load_records(source)
    path = VALIDATION / '年度时间外OOF_全部站点日预测.csv'
    if digest(path) != meta['output_sha256'][path.name]:
        raise ValueError('Strict OOF prediction hash differs from its metadata')
    oof = pd.read_csv(path, parse_dates=['Date'], float_precision='round_trip')
    source_rows = data.set_index('source_excel_row').loc[oof.source_excel_row].reset_index()
    pd.testing.assert_frame_equal(oof[KEYS], source_rows[KEYS])
    np.testing.assert_array_equal(oof.CPM, source_rows.CPM)
    if len(oof) != 24974 or oof.source_excel_row.duplicated().any():
        raise ValueError('Unexpected strict OOF row coverage')
    for column in SHIFT_COLUMNS:
        if column not in oof:
            oof[column] = source_rows[column]
    if not np.isfinite(oof[['pred_' + name for name in MODELS]].to_numpy()).all():
        raise ValueError('Nonfinite strict OOF predictions')
    flags = pd.read_csv(FLAGS)
    oof, shifts = fold_references(data, oof)
    oof['source_flag'] = oof.source_excel_row.isin(flags.source_excel_row)
    ordinary, tails = subgroup_scores(oof)
    monthly, daily, trends = residual_time_tables(oof)
    design, specs, _ = design_matrix(data)
    plateaus = time_feature_plateaus(data, oof, design, specs, threads)
    original = json.loads((ORIGINAL / '建模元数据.json').read_text(encoding='utf-8'))
    split, split_predictions, split_meta = split_comparisons(data, design, specs, original, flags, threads)
    tables = {
        'OOF逐站日残差与训练分位.csv': oof,
        'OOF分年季节气象类站点缺陷.csv': ordinary,
        'OOF训练分位浓度分层缺陷.csv': tails,
        '各折训练测试分布漂移.csv': shifts,
        'OOF月度残差与振幅.csv': monthly,
        'OOF逐日残差.csv': daily,
        'OOF折内残差时间趋势.csv': trends,
        'elapsed_years未来钳制诊断.csv': plateaus,
        '分割方式固定模型对照.csv': split,
        '分割固定模型逐行预测.csv': split_predictions,
    }
    for filename, table in tables.items():
        write_csv(table, out / filename)
    write_notes(out, ordinary, tails, shifts, plateaus, split)
    metadata = {
        'source': str(source.resolve()), 'source_sha256': digest(source),
        'OOF_predictions': str(path.resolve()), 'OOF_sha256': digest(path),
        'OOF_metadata_sha256': digest(meta_path), 'source_flags_sha256': digest(FLAGS),
        'source_records': len(data), 'OOF_records': len(oof), 'OOF_dates': oof.Date.nunique(),
        'OOF_models': MODELS, 'residual_sign': 'prediction minus observation',
        'concentration_threshold_reference': 'Each outer-fold strictly earlier training records. '
                                             'P75/P90 overall and within season are both supplied.',
        'subgroup_inference': 'Descriptive fixed-prediction diagnostics with site-day weights. '
                              'Small subgroup R2 may be unstable or negative.',
        'time_trends': 'Daily site-mean residuals with dates equally weighted. Fold-internal slopes '
                       'can include season changes and do not isolate a causal time effect.',
        'same_date_weather_groups': 'Nine stations share the same Day_* sequence on overlapping dates. '
                                    '1342A supplies the second sequence.',
        'split_comparison': split_meta, 'new_parameter_search': False,
        'diagnostics_used_to_select_future_parameters': False,
        'outputs_sha256': {filename: digest(out / filename) for filename in tables},
        'notes_sha256': digest(out / '缺陷诊断说明.md'), 'script_sha256': digest(Path(__file__)),
    }
    (out / '模型缺陷诊断元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )
    print('MODEL_FAILURE_DIAGNOSTICS_COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(args.out, args.threads)
