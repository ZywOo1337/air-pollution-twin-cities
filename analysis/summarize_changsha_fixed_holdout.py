"""Compare tuned and archived models on one fixed set of station-day records."""
from optimize_changsha_fixed_holdout import (
    DEST, PAPER, TEST_START, bootstrap_scores, error_metrics, np, pd, prepare,
)
from test_changsha_history_features import historical_features


def main():
    data, *_ = prepare()
    frame = pd.read_csv(DEST / '逐站日预测.csv', parse_dates=['Date'])
    memory = pd.read_csv(DEST / '污染背景参照_逐站日预测.csv', parse_dates=['Date'])
    keys = ['source_excel_row', 'Site', 'Date', 'CO3', 'CPM']
    alignment = [*keys, 'state', 'custom_year', 'get_season', 'baseline']
    pd.testing.assert_frame_equal(frame[alignment], memory[alignment])
    frame['pollution_memory'] = memory.pollution_memory
    test = data.Date.ge(TEST_START)
    pd.testing.assert_frame_equal(
        frame[keys], data.loc[test, keys].reset_index(drop=True), check_dtype=False,
    )
    history, _, _ = historical_features(data)
    lag = history.loc[test, 'hist_CPM_lag1'].to_numpy()
    train = data.loc[~test].assign(calendar_month=data.Date[~test].dt.month)
    frame['calendar_month'] = frame.Date.dt.month
    medians = train.groupby(['Site', 'calendar_month']).CPM.median().rename('station_month_median')
    frame = frame.join(medians, on=['Site', 'calendar_month'], validate='many_to_one', sort=False)
    assert frame.station_month_median.notna().all()
    assert frame[keys].equals(memory[keys])
    frame['previous_day'] = np.where(np.isfinite(lag), lag, frame.station_month_median)

    models = ['baseline', 'retuned', 'weather_history', 'old_gases', 'gas_history',
              'previous_day', 'pollution_memory']
    q90 = float(train.CPM.quantile(.90))
    scores = bootstrap_scores(frame, models, q90)
    persistence = bootstrap_scores(frame, ['previous_day', 'pollution_memory'], q90)
    persistence = persistence[persistence.model.eq('pollution_memory')]
    persistence = persistence[['scope', 'model', 'RMSE_improvement_lo', 'RMSE_improvement_hi',
                               'MAE_improvement_lo', 'MAE_improvement_hi']]
    persistence = persistence.rename(columns={
        column: f'vs_previous_day_{column}' for column in persistence.columns[2:]
    })
    scores = scores.merge(persistence, on=['scope', 'model'], how='left', validate='one_to_one')
    scores.to_csv(PAPER / '全部方案_同样本验证及配对区间.csv', index=False, encoding='utf-8-sig')
    frame[['source_excel_row', 'Site', 'Date', 'CPM', 'state', 'previous_day']].assign(
        observed_previous_day=np.isfinite(lag)
    ).to_csv(DEST / '前一日持久性参照_逐站日预测.csv', index=False, encoding='utf-8-sig')

    by_period = []
    for key in ('custom_year', 'get_season'):
        for group, part in frame.groupby(key, sort=True):
            for model in models:
                by_period.append(dict(
                    period=key, group=group, model=model, dates=part.Date.nunique(),
                    **error_metrics(part.CPM.to_numpy(), part[model].to_numpy()),
                ))
    pd.DataFrame(by_period).to_csv(
        PAPER / '全部方案_逐年与分季节验证.csv', index=False, encoding='utf-8-sig',
    )
    print('验证站点日 / 站点 / 日期 / 前一日观测缺失',
          len(frame), frame.Site.nunique(), frame.Date.nunique(), np.isnan(lag).sum())
    print(scores.loc[scores.scope.eq('全部')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
