"""Trace the second-round results to the workbook and refit the reported models."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from refine_changsha_pollution_model import (
    CANDIDATES, DEST, PAPER, RAW, REPORT, ROUNDS, TEST_START, YEARS, json, make_design,
    matrix, np, pd, prepare, select, xgb, fit_inputs,
)
from model_changsha_pm25_ozone import ROOT
from test_changsha_history_features import POLLUTION_HISTORY

WORKBOOK = ROOT / '00_论文工作台/02_研究方案与数据/长沙原始数据/CS_airmet_new_PMMDA8CONO2SO2.xlsx'
METADATA = ['source_excel_row', 'Date', 'Site', 'CPM', 'CO3']
AUDIT_LOG = REPORT / '第二轮_真实性复核.txt'


def audit_source(data, original):
    digest = sha256(WORKBOOK.read_bytes()).hexdigest()
    assert sha256(original.read_bytes()).hexdigest() == digest
    source = pd.read_excel(WORKBOOK, sheet_name='Sheet1', engine='openpyxl')
    source['source_excel_row'] = np.arange(2, len(source) + 2)
    source['Date'] = pd.to_datetime(source.Date)
    assert len(source) == len(data) == 35646 and source.Site.nunique() == 10
    assert not source.duplicated(['Site', 'Date']).any()
    source = source.set_index('source_excel_row').loc[data.source_excel_row].reset_index()
    pd.testing.assert_frame_equal(source, data[source.columns], check_dtype=False, check_exact=True)
    speed = np.hypot(source.Day_U10, source.Day_V10)
    angle = np.mod(np.degrees(np.arctan2(-source.Day_U10, -source.Day_V10)), 360)
    np.testing.assert_allclose(data.Wind_speed, speed, rtol=0, atol=1e-9)
    np.testing.assert_allclose(data.Wind_from_deg, angle, rtol=0, atol=1e-9)
    return digest, len(source.columns)-1


def audit_lag(data, design, features):
    indexed = data.set_index(['Site', 'Date'])
    prior = {}
    for offset in range(1, 8):
        keys = pd.MultiIndex.from_arrays([data.Site, data.Date - pd.Timedelta(days=offset)])
        prior[offset] = indexed[['CPM', 'CO3', 'CCO', 'CNO2', 'CSO2']].reindex(keys)
    for name, raw in [('hist_CPM_lag1', 'CPM'), ('hist_CO3_lag1', 'CO3'),
                      ('lag1_CCO', 'CCO'), ('lag1_CNO2', 'CNO2'), ('lag1_CSO2', 'CSO2')]:
        np.testing.assert_array_equal(design[name], prior[1][raw].to_numpy(np.float32))
    for days in (3, 7):
        expected = np.mean([prior[k].CPM.to_numpy(float) for k in range(1, days + 1)], axis=0)
        np.testing.assert_array_equal(design[f'hist_CPM_mean_prev{days}'], expected.astype(np.float32))
    donors = data.pivot(index='Date', columns='Site', values='CPM')
    previous = donors.reindex(data.Date - pd.Timedelta(days=1)).to_numpy(dtype=float, copy=True)
    previous[np.arange(len(data)), donors.columns.get_indexer(data.Site)] = np.nan
    counts = np.isfinite(previous).sum(axis=1)
    expected = np.divide(np.nansum(previous, axis=1), counts, where=counts > 0,
                         out=np.full(len(data), np.nan))
    np.testing.assert_array_equal(design.other_sites_pm_lag1, expected.astype(np.float32))
    blocked = {'CPM', 'state', 'pm50', 'vc50', 'Regime_code', 'Kmeans_cluster', 'source_excel_row'}
    assert all(not blocked.intersection(columns) for columns in features.values())


def audit_groups(data, archived, train):
    view = data.assign(vent=data.Wind_speed * data.Day_BLH)
    keys = ['Site', 'get_season']
    thresholds = view[train].groupby(keys).agg(vent_median=('vent', 'median'), pm_median=('CPM', 'median'))
    holdout = view[~train].join(thresholds, on=keys, validate='many_to_one')
    state = 1 + 2 * holdout.vent.lt(holdout.vent_median).astype(int) + holdout.CPM.le(holdout.pm_median)
    np.testing.assert_array_equal(state, archived.state)
    return state.value_counts().sort_index().tolist()


def refit(data, design, columns, cfg, cutoff, stop=None):
    candidate = (cfg['history'], int(cfg['depth']), float(cfg['tail_weight']))
    train, weights, residual, offset, _, parameters = fit_inputs(
        data, design, cfg['route'], candidate, cutoff,
    )
    use = data.Date.ge(cutoff)
    if stop is not None:
        use &= data.Date.lt(stop)
    assert data.Date[train].max() < data.Date[use].min()
    model = xgb.train(parameters, matrix(design, residual, columns, train, weights),
                      num_boost_round=int(cfg['rounds']))
    prediction = model.predict(matrix(design, residual, columns, use)).astype(float)
    if cfg['route'] == 'ridge_plus_xgb':
        prediction += offset[use.to_numpy()]
    return use, prediction


def calculate(y, prediction):
    error = prediction - y
    sse = np.square(error).sum()
    return dict(n=len(y), R2=1 - sse / np.square(y-y.mean()).sum(),
                RMSE=np.sqrt(sse/len(y)), MAE=np.abs(error).mean(), bias=error.mean())


def main(original):
    data, weather, *_ = prepare()
    sha, raw_columns = audit_source(data, original)
    design, routes = make_design(data, weather)
    audit_lag(data, design, routes)
    archived = pd.read_csv(RAW / '逐站日预测.csv', parse_dates=['Date'], float_precision='round_trip')
    train = data.Date.lt(TEST_START)
    pd.testing.assert_frame_equal(archived[METADATA], data.loc[~train, METADATA].reset_index(drop=True),
                                  check_dtype=False, check_exact=True)
    groups = audit_groups(data, archived, train)
    print(f'原表逐格核对完成，{len(data):,} 条 × {raw_columns} 列，已复核训练切分和四情景', flush=True)

    curves = {(route, candidate, year): np.load(
        RAW / 'validation_curves' / f'{route}_{candidate[0]}_{candidate[1]}_{candidate[2]}_{year}_{ROUNDS}.npy',
        allow_pickle=False) for route in routes for candidate in CANDIDATES for year in YEARS}
    assert all(c.shape == (2, ROUNDS) and np.isfinite(c).all() for c in curves.values())
    _, winners = select(curves, routes)
    configs = {}
    columns = {}
    for name in ('refined', 'high_tail'):
        saved = json.loads((RAW / f'{name}.json').read_text('utf-8'))
        assert saved['training'] == winners[name] and saved['tree_columns'] == routes[winners[name]['route']]
        configs[name], columns[name] = saved['training'], saved['tree_columns']
    old = pd.read_csv(PAPER / '污染背景参照_训练期逐年调参.csv')
    configs['pollution_memory'] = dict(route='pollution_memory', **old.loc[old.cv_rmse.idxmin()].to_dict())
    columns['pollution_memory'] = [*weather.columns, 'CO3', *POLLUTION_HISTORY]

    # These fits start from the data and the locked parameters. No model weights are loaded.
    with ThreadPoolExecutor(max_workers=6) as pool:
        final = {name: pool.submit(refit, data, design, columns[name], cfg, TEST_START)
                 for name, cfg in configs.items()}
        folds = {(name, year): pool.submit(
            refit, data, design, columns[name], cfg,
            pd.Timestamp(year, 3, 1), pd.Timestamp(year+1, 3, 1),
        ) for name, cfg in configs.items() for year in YEARS}
        predictions = {name: result.result()[1] for name, result in final.items()}
        fold_scores = {}
        for (name, year), job in folds.items():
            use, prediction = job.result()
            assert data.Date[use].max() < TEST_START
            y = data.CPM[use].to_numpy(float)
            score = calculate(y, prediction)['RMSE']
            np.testing.assert_allclose(score, configs[name][f'RMSE_{year}'], rtol=0, atol=1e-5)
            if name != 'pollution_memory':
                cutoff = pd.Timestamp(year, 3, 1)
                peak = y >= data.CPM[data.Date.lt(cutoff)].quantile(.90)
                high = calculate(y[peak], prediction[peak])['RMSE']
                np.testing.assert_allclose(high, configs[name][f'peak_RMSE_{year}'], rtol=0, atol=1e-5)
            fold_scores[name, year] = score

    y = archived.CPM.to_numpy(float)
    threshold = float(data.CPM[train].quantile(.90))
    assert threshold == 87
    metrics = pd.read_csv(REPORT / '第二轮_同样本验证及配对区间.csv')
    masks = {'全部': np.ones(len(y), dtype=bool), '训练期P90以上': y >= threshold}
    masks.update({f'情景{k}': archived.state.eq(k).to_numpy() for k in range(1, 5)})
    log = [
        '长沙 PM₂.₅ 第二轮模型真实性复核',
        f'原始 Excel SHA-256 {sha}',
        f'工作台副本与用户提供的文件 SHA-256 一致。逐行核对原始字段 {len(data):,} 条 × {raw_columns} 列。',
        f'站点 {data.Site.nunique()} 个。训练 {train.sum():,} 条，{data.Date[train].min().date()} 至 {data.Date[train].max().date()}。',
        f'留出复核 {(~train).sum():,} 条，{data.Date[~train].min().date()} 至 {data.Date[~train].max().date()}。',
        f'四情景计数 {groups}。训练期 PM₂.₅ 第90百分位 {threshold:g}，留出期达到该值 {masks["训练期P90以上"].sum()} 条。',
        '按原表键重算前期污染特征及其他站点前一日 PM₂.₅。核对当日 PM₂.₅ 和情景标签不在模型输入列中。',
        '检查 96 份训练期验证曲线。以下三个模型各自重新拟合四个年度验证折与完整训练期，未读取保存的权重。',
        f'XGBoost {xgb.__version__}。',
        '',
    ]
    for name, prediction in predictions.items():
        if name == 'pollution_memory':
            np.testing.assert_array_equal(prediction.astype(np.float32), archived[name].to_numpy(np.float32))
        else:
            np.testing.assert_allclose(prediction, archived[name], rtol=0, atol=1e-10)
        log.append(f'{name} 逐条预测最大绝对差 {np.abs(prediction-archived[name]).max():.9g}')
        log.append('逐年复训 RMSE ' + '，'.join(f'{year} 年 {fold_scores[name,year]:.6f}' for year in YEARS))
        for scope, use in masks.items():
            recalculated = calculate(y[use], prediction[use])
            reference = metrics.loc[metrics.scope.eq(scope) & metrics.model.eq(name)].iloc[0]
            for metric, value in recalculated.items():
                np.testing.assert_allclose(value, reference[metric], rtol=0, atol=1e-7)
            log.append(f'  {scope} ' + '  '.join(f'{k} {v:.6f}' for k, v in recalculated.items()))
        log.append('')
    AUDIT_LOG.write_text('\n'.join(log), encoding='utf-8-sig')
    print('\n'.join(log), flush=True)


if __name__ == '__main__':
    import sys
    main(Path(sys.argv[1]))
