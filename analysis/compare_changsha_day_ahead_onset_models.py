"""Compare independent day-ahead models on identical observed onset risk sets."""
from changsha_day_ahead_onset_simple import KEYS, OUT, block_draws, np, pd, resampled_ap, write_csv
from check_changsha_onset_washout import equal_workload
from sklearn.metrics import average_precision_score


def main():
    tree = pd.read_csv(OUT.parent/'提前日_滚动时间外评分.csv',parse_dates=['Date'])
    tree = tree[tree.onset_eligible].copy()
    tree['quantile'] = tree['quantile'].map({'P75':.75,'P90':.90})
    model = pd.read_csv(OUT/'次日新发_逐站点日风险.csv',parse_dates=['Date'])
    methods = ['past_weather','past_pollution','past_both','past_both_delay','special_onset']
    frame = model.merge(tree[KEYS+['quantile','event','persistence_d1']+methods],
                        on=KEYS+['quantile'],validate='one_to_one')
    assert len(model)==len(frame)==len(tree)==47831
    np.testing.assert_array_equal(frame.onset,frame.event)
    # The simple baseline uses yesterday's seasonal threshold. The tree archive uses
    # the target day's threshold when scoring the same prior pollution measurements.
    frame = frame.rename(columns={'persistence_d1':'persistence_target_cut'})
    results = []
    for q, targets in frame.groupby('quantile'):
        data = targets.reset_index(drop=True)
        label = data.onset.to_numpy(bool)
        series = ['persistence','persistence_target_cut','history_logit','past_weather_logit','past_weather_spline',
                  'delayed_weather_proxy',*methods]
        location, reps = block_draws(data)
        boot = {name:np.asarray(resampled_ap(label,data[name].to_numpy(),(w[location] for w in reps[::2])))
                for name in series}
        base = average_precision_score(label,data.persistence)
        for model_name in series:
            ap = average_precision_score(label,data[model_name])
            left,right = np.nanquantile(boot[model_name]-boot['persistence'],[.025,.975])
            flags, hits = np.sum([equal_workload(part,part[model_name].to_numpy(),part.onset.to_numpy(bool))
                                  for _,part in data.groupby('custom_year')],axis=0)
            results.append(dict(quantile=q,method=model_name,n=len(data),onsets=int(label.sum()),
                                onset_dates=data.Date[label].nunique(),AP=ap,increment_AP=ap-base,
                                lo95=left,hi95=right,flags=flags,hits=hits,recall=hits/label.sum(),
                                precision=hits/flags))
    stats = pd.DataFrame(results)
    write_csv(stats,OUT/'起始日_线性与树模型同风险集对照.csv')
    print(stats.round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
