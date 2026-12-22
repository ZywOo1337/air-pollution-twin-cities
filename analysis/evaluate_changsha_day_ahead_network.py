"""Verify whether prior-day readings from other stations improve new-event skill."""
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from evaluate_changsha_day_ahead import allocation,inputs,mask_subset
from model_changsha_pm25_ozone import np,pd,write_csv
from sklearn.metrics import average_precision_score
from train_changsha_day_ahead_joint import KEYS,OUT


def main():
    baseline=inputs()
    folder=OUT/'network'
    extra=pd.read_csv(folder/'提前日_站网留出评分.csv',parse_dates=['Date'])
    frame=baseline.merge(extra[[*KEYS,'quantile','event','onset_eligible','network','network_onset']],
                         on=[*KEYS,'quantile'],validate='one_to_one',suffixes=('','_check'))
    assert len(frame)==len(baseline)==len(extra)
    for field in ['event','onset_eligible']:
        np.testing.assert_array_equal(frame[field],frame[field+'_check'])
    forecasts,comparisons=[],[]
    for endpoint,data in frame.groupby('quantile'):
        for cohort in ['all','onset_risk','ongoing_risk']:
            sample=data[mask_subset(data,cohort)].reset_index(drop=True)
            options=['persistence_d1','past_pollution','past_both','network']
            if cohort=='onset_risk':
                options+=['special_onset','network_onset']
            y=sample.event.to_numpy(bool)
            location,draw=block_draws(sample)
            simulations={}
            for model in options:
                score=sample[model].to_numpy(float)
                ap=average_precision_score(y,score)
                alerts=allocation(sample,score,.10)
                hits=(alerts*y).sum()
                forecasts.append(dict(quantile=endpoint,cohort=cohort,model=model,n=len(y),events=int(y.sum()),
                                      dates=sample.Date[y].nunique(),AP=ap,alerts=alerts.sum(),hits=hits,
                                      recall=hits/y.sum(),precision=hits/alerts.sum()))
                simulations[model]=np.asarray(resampled_ap(y,score,(w[location] for w in draw[::2])))
            for model in [m for m in options if m.startswith('network')]:
                methods=['persistence_d1','special_onset' if model=='network_onset' else 'past_both']
                for comparator in methods:
                    lo,hi=np.nanquantile(simulations[model]-simulations[comparator],[.025,.975])
                    comparisons.append(dict(quantile=endpoint,cohort=cohort,model=model,baseline=comparator,
                                            gain=average_precision_score(y,sample[model])-
                                            average_precision_score(y,sample[comparator]),lo95=lo,hi95=hi))
    write_csv(pd.DataFrame(forecasts),folder/'提前日_站网筛查与AP.csv')
    table=pd.DataFrame(comparisons)
    write_csv(table,folder/'提前日_站网增益区间.csv')
    print(table.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
