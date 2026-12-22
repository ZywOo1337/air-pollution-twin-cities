"""Verify common holdout rows and summarize the hourly-resolution sensitivity comparisons."""
from compare_changsha_intraday_residual import (
    BASE, DEST, EIGHTH, FESTIVALS, KEYS, RAW, REPORT, bootstrap_scores, json, np, pd,
)


MODELS = {
    'daily_residual': ('tenth_round', '日值残差修正'),
    'hourly_residual': ('tenth_round', '小时气象残差修正'),
    'city_jump_risk': ('tenth_round_risk', '日值骤升风险修正'),
    'city_jump_risk_matched': ('tenth_round_risk_matched', '日值骤升风险修正（同配置）'),
    'city_jump_risk_hourly': ('tenth_round_risk_hourly', '小时气象骤升风险修正（00时起算）'),
    'city_jump_risk_hourly_08': ('tenth_round_risk_hourly_08', '小时气象骤升风险修正（08时起算）'),
    'city_jump_risk_hourly_08_matched': ('tenth_round_risk_hourly_08_matched', '08时窗口（同配置）'),
}


def main():
    fields = [*KEYS, 'state', 'custom_year', 'get_season', BASE]
    predictions = pd.read_csv(EIGHTH / 'matched_predictions.csv', parse_dates=['Date'], float_precision='round_trip')
    predictions = predictions[fields].copy()
    assert len(predictions) == 7304 and predictions.Date.nunique() == 731
    classification = []
    for model, (directory, label) in MODELS.items():
        home = DEST / directory
        candidate = pd.read_csv(home / 'predictions.csv', parse_dates=['Date'], float_precision='round_trip')
        pd.testing.assert_frame_equal(predictions[fields], candidate[fields], check_exact=True)
        predictions[model] = candidate[model].to_numpy()
        if (home / 'date_risk_metrics.json').is_file():
            stats = json.loads((home / 'date_risk_metrics.json').read_text('utf-8'))
            assert stats['adjusted_station_days'] == predictions[model].ne(predictions[BASE]).sum()
            classification.append(dict(model=model, description=label, **stats))
    no_holiday = ~predictions.Date.isin(pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1, 0, 1)]))
    cutoff = json.loads((EIGHTH / 'locked_weights.json').read_text('utf-8'))['thresholds'][1]
    scores = []
    incremental = []
    for group, part in [('全部日期', predictions), ('排除春节邻日', predictions.loc[no_holiday].reset_index(drop=True))]:
        scores.append(bootstrap_scores(part, [BASE, *MODELS], cutoff).assign(date_filter=group))
        same_parameters = ['city_jump_risk_matched', 'city_jump_risk_hourly', 'city_jump_risk_hourly_08_matched']
        options = bootstrap_scores(part, same_parameters, cutoff).assign(date_filter=group)
        incremental.append(options)
    labels = {BASE: '第八轮', **{model: desc for model, (_, desc) in MODELS.items()}}
    unified = pd.concat(scores, ignore_index=True)
    unified.insert(2, 'description', unified.model.map(labels))
    unified.to_csv(REPORT / '第十轮_全部模型同样本验证.csv', index=False, encoding='utf-8-sig')
    fixed = pd.concat(incremental, ignore_index=True)
    fixed.insert(2, 'description', fixed.model.map(labels))
    fixed.to_csv(REPORT / '第十轮_小时信息同配置对照.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(classification).to_csv(REPORT / '第十轮_骤升分类与触发对照.csv', index=False, encoding='utf-8-sig')
    predictions.to_csv(RAW / 'matched_predictions.csv', index=False, encoding='utf-8-sig')
    show = ['date_filter', 'scope', 'description', 'RMSE', 'MAE', 'R2', 'RMSE_improvement_lo', 'RMSE_improvement_hi']
    print(fixed.loc[fixed.scope.isin(['全部', '训练期P90以上']), show].round(5).to_string(index=False), flush=True)
    print(pd.DataFrame(classification).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
