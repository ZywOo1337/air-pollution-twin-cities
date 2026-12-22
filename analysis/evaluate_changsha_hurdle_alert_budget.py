"""Compare compound-tail rankings at equal historical screening budgets."""

from optimize_changsha_joint_hurdle import OUT, block_draws, np, pd, write_csv


MODELS = ['old_season','old_direct','direct','independence','o3_then_pm','pm_then_o3',
          'hurdle_average','direct_hurdle_average','inner_selected']
BUDGETS = [.025,.05,.10]


def alert_ids(scores, dates, rows, cutoff):
    # In tied scores, rotate priority across dates using deterministic keys.
    # No event outcome participates in ranking or tie-breaking.
    ranked = scores.assign(day=dates, key=rows).sort_values(
        ['score','day','key'],ascending=[False,True,True],kind='stable')
    n=max(1,int(round(cutoff*len(ranked))))
    return ranked.head(n).index.to_numpy()


def prospective(frame, model, budget):
    groups = frame.groupby('Date',sort=True).indices
    days = np.array(list(groups), dtype='datetime64[D]')
    values = frame[model].to_numpy()
    alerts = np.zeros(len(frame),dtype=bool)
    dates = frame.Date.to_numpy(dtype='datetime64[D]')
    for day in days[days>=np.datetime64('2019-03-01')]:
        window = (dates<day)&(dates>=day-np.timedelta64(365,'D'))
        assert dates[window].max()<day and window.sum()>1800
        threshold = np.quantile(values[window],1-budget)
        selected = dates==day
        alerts[selected] = values[selected]>=threshold
    return alerts


def main():
    data = pd.read_csv(OUT/'两阶段模型_时间外分数.csv',parse_dates=['Date'])
    rows,differences,prospective_rows = [],[],[]
    for label,frame in data.groupby('quantile'):
        frame=frame.reset_index(drop=True)
        days = frame.Date.astype('int64').to_numpy()//86400
        day_keys = days ^ (days<<13)
        row_keys = (frame.source_excel_row.to_numpy(dtype='int64')*1103515245) % (2**31)
        observed=frame.joint_high.to_numpy()
        location,draws=block_draws(frame)
        simulated = draws[::2] @ np.bincount(location,weights=observed,minlength=draws.shape[1])
        for budget in BUDGETS:
            comparisons = {}
            for model in MODELS:
                alerts=np.zeros(len(frame),dtype=bool)
                for _, indices in frame.groupby('custom_year').groups.items():
                    sorted_ids=alert_ids(frame.loc[indices,[model]].rename(columns={model:'score'}),
                                         day_keys[indices],row_keys[indices],budget)
                    alerts[sorted_ids]=True
                hit=alerts&observed
                n=len(frame)
                records=len(np.flatnonzero(observed))
                captures=int(hit.sum())
                accepted=int(alerts.sum())
                rows.append(dict(quantile=label,model=model,budget=budget,n=n,events=records,
                                 alerts=accepted,hit=captures,alert_share=accepted/n,
                                 precision=captures/accepted,recall=captures/records,
                                 positives_dates=frame.Date[observed].nunique(),
                                 captured_dates=frame.Date[hit].nunique()))
                date_hits=np.bincount(location,weights=hit,minlength=draws.shape[1])
                bootstrap=draws[::2] @ date_hits / simulated
                comparisons[model]=(captures/records,bootstrap)
                if model in ('old_season','old_direct','direct_hurdle_average','hurdle_average'):
                    past_alerts = prospective(frame,model,budget)
                    support = frame.Date.ge(pd.Timestamp(2019,3,1)).to_numpy()
                    for year, retain in [('all',support), *[(int(y),frame.custom_year.eq(y).to_numpy())
                                                            for y in range(2019,2025)]]:
                        hits=(past_alerts&observed&retain).sum()
                        accepts=(past_alerts&retain).sum()
                        event=(observed&retain).sum()
                        prospective_rows.append(dict(
                            quantile=label,model=model,year=year,
                            nominal_rate=budget,n=retain.sum(),events=event,
                            alerts=accepts,actual_rate=accepts/retain.sum(),tp=hits,
                            precision=hits/max(1,accepts),recall=hits/event))
            reference, baseline=comparisons['old_season']
            for model,(estimate,distribution) in comparisons.items():
                lo,hi=np.quantile(distribution-baseline,[.025,.975])
                differences.append(dict(quantile=label,model=model,budget=budget,
                                        recall_gain=estimate-reference,lo95=lo,hi95=hi))
    write_csv(pd.DataFrame(rows),OUT/'相同筛查比例_精确率召回率.csv')
    write_csv(pd.DataFrame(differences),OUT/'相同筛查比例_召回率增量区间.csv')
    write_csv(pd.DataFrame(prospective_rows),OUT/'前365天滚动阈值_预警性能.csv')
    print(pd.DataFrame(rows).query('budget == .05').round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
