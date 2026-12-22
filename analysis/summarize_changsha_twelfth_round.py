"""Join same-station-day predictions and audit severe and previously missed events."""
from compare_changsha_hourly_sequences import (
    BASE, CITY, DEST, FESTIVALS, KEYS, ORIGINAL, OUT, REPORT, TEST_START, bootstrap_scores,
    case_stats, np, pd, prepare,
)


def main():
    keys = [*KEYS, 'state', 'custom_year', 'get_season', BASE, CITY, 'jump_probability']
    read = dict(parse_dates=['Date'], float_precision='round_trip')
    old = pd.read_csv(ORIGINAL/'predictions.csv', **read)
    table = old[keys].copy()
    prepared, *_ = prepare()
    prior = prepared.Date.lt(TEST_START)
    late = prepared.loc[~prior].reset_index(drop=True)
    pd.testing.assert_frame_equal(table[KEYS], late[KEYS], check_dtype=False)
    assert len(table) == 7304 and table.Date.nunique() == 731 and table.Site.nunique() == 10
    sources = {
        DEST/'eleventh_consensus': ('single_window',),
        OUT: ('daily_control', 'hourly_sequence', 'hourly_sequence_accuracy'),
        DEST/'twelfth_gate': ('missed_rise_extension',),
        DEST/'twelfth_previous_error': ('previous_error_assimilation',),
        DEST/'twelfth_protected_blend': ('protected_hourly_sequence',),
        DEST/'twelfth_matched_daily': ('daily_matched',),
    }
    for directory, names in sources.items():
        frame = pd.read_csv(directory/'predictions.csv', **read)
        pd.testing.assert_frame_equal(table[keys], frame[keys], check_exact=True)
        selected = [name for name in names if name in frame]
        assert selected
        for name in selected:
            table[name] = frame[name].to_numpy()
    assert np.isfinite(table.select_dtypes(include='number')).all().all()
    columns = [CITY, BASE, *[column for column in table if column not in keys]]
    threshold = np.quantile(prepared.loc[prior, 'CPM'],.9)
    calendar = pd.concat([FESTIVALS+pd.Timedelta(days=i) for i in (-1,0,1)])
    study_day = ~table.Date.isin(calendar)
    a = bootstrap_scores(table, columns, threshold).assign(date_filter='全部日期')
    b = bootstrap_scores(table.loc[study_day].reset_index(drop=True), columns, threshold).assign(date_filter='排除春节邻日')
    score = pd.concat([a,b], ignore_index=True)
    score.to_csv(REPORT/'第十二轮_汇总同样本验证.csv', index=False, encoding='utf-8-sig')
    against_previous = bootstrap_scores(table, ['single_window','protected_hourly_sequence'], threshold)
    against_previous.to_csv(REPORT/'第十二轮_相对第十一轮同样本配对.csv',index=False,encoding='utf-8-sig')
    observed = table.CPM.to_numpy()
    lag_index = pd.MultiIndex.from_arrays([table.Site, table.Date-pd.Timedelta(days=1)])
    yesterday = prepared.set_index(['Site','Date']).CPM.reindex(lag_index).to_numpy()
    delta = observed-yesterday
    high = observed >= threshold
    event_rate = pd.read_csv(ORIGINAL/'date_risk.csv',parse_dates=['date'])
    missed = event_rate.loc[event_rate.event & event_rate.eligible & event_rate.probability.le(.15),'date']
    cohorts = {
        '高浓度骤升':high & (delta>70.), '非春节邻日骤升':high & (delta>70.) & study_day,
        '高浓度回落':high & (delta< -30.), '实测200及以上':observed>=200.,
        '第十轮未触发的全市骤升日期':table.Date.isin(missed),
    }
    assert sum(cohorts['高浓度骤升']) == 52 and missed.size == 3
    event = pd.DataFrame([case_stats(table, mask, label, m, reference=CITY)
                          for label,mask in cohorts.items() for m in columns])
    event.to_csv(REPORT/'第十二轮_汇总骤升回落与高值.csv',index=False,encoding='utf-8-sig')
    table.to_csv(OUT/'matched_predictions.csv',index=False,encoding='utf-8-sig')
    print(score[score.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(against_previous[against_previous.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),
          flush=True)
    print(event[event.scope.isin(['高浓度骤升','第十轮未触发的全市骤升日期','实测200及以上'])]
          .round(4).to_string(index=False),flush=True)


if __name__ == '__main__':
    main()
