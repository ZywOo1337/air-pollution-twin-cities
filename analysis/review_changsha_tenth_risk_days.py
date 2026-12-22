"""Attribute the date-wide risk correction's change in squared error to hits and false alerts."""
import argparse

from compare_changsha_longer_memory import BASE, DEST, PAPER, np, pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hourly', action='store_true')
    hourly = parser.parse_args().hourly
    directory = DEST / ('tenth_round_risk_hourly' if hourly else 'tenth_round_risk')
    model = 'city_jump_risk_hourly' if hourly else 'city_jump_risk'
    predictions = pd.read_csv(directory / 'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    risk = pd.read_csv(directory / 'date_risk.csv', parse_dates=['date']).set_index('date')
    assert len(predictions) == 7304 and risk.index.is_unique and risk.eligible.all()
    floor = pd.read_csv(directory / 'locked_candidate.csv').floor.item()
    risk['triggered'] = risk.probability.gt(floor)
    joined = predictions.join(risk[['event', 'triggered']], on='Date', validate='m:1')
    assert joined.triggered.eq(joined[model].ne(joined[BASE])).all()
    joined['before_abs'] = (joined[BASE] - joined.CPM).abs()
    joined['after_abs'] = (joined[model] - joined.CPM).abs()
    joined['before_sq'], joined['after_sq'] = joined.before_abs.pow(2), joined.after_abs.pow(2)
    groups = []
    for (event, triggered), subset in joined.groupby(['event', 'triggered'], sort=False):
        before, after = subset.before_sq.sum(), subset.after_sq.sum()
        groups.append(dict(
            actual_citywide_rise=event, correction_triggered=triggered, dates=subset.Date.nunique(),
            station_days=len(subset), before_rmse=np.sqrt(before / len(subset)),
            after_rmse=np.sqrt(after / len(subset)), sse_change=after-before,
        ))
    results = pd.DataFrame(groups)
    np.testing.assert_allclose(results.sse_change.sum(), (joined.after_sq - joined.before_sq).sum(), atol=1e-9)
    suffix = '_逐小时' if hourly else ''
    result_path = PAPER / '第十轮优化' / f'第十轮_骤升风险{suffix}_触发误差分解.csv'
    results.to_csv(result_path, index=False, encoding='utf-8-sig')
    print(results.round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
