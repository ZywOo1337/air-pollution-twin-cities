"""Try a past-only balance between the fitted model and simple persistence."""
from optimize_changsha_joint_lag import OUT
from changsha_paired_rh_solar import block_draws
from compare_changsha_joint_outcome_routes import resampled_ap
from model_changsha_pm25_ozone import np, pd, write_csv
from sklearn.metrics import average_precision_score


WEIGHTS = np.linspace(0,1,5)


def rank(points, history):
    clean = np.sort(history)
    return (np.searchsorted(clean,points,side='left')+np.searchsorted(clean,points,side='right')+1)/(2*(len(clean)+1))


def main():
    frame = pd.read_csv(OUT/'既往浓度消融_留出预测.csv',parse_dates=['Date'])
    rows, decisions = [], []
    for q, series in frame.groupby('quantile'):
        for year in range(2020,2025):
            before = series[series.custom_year.isin([year-2,year-1])]
            after = series[series.custom_year.eq(year)]
            assert before.Date.max()<after.Date.min()
            names = ['persistence','yesterday']
            past = [rank(before[n],before[n]) for n in names]
            current = [rank(after[n],before[n]) for n in names]
            scores = [average_precision_score(before.truth,w*past[0]+(1-w)*past[1]) for w in WEIGHTS]
            chosen = WEIGHTS[int(np.argmax(scores))]
            decisions.append(dict(quantile=q,year=year,persistence_weight=chosen,inner_AP=max(scores)))
            rows.append(after[['Site','Date','source_excel_row','quantile','truth','custom_year','get_season']].assign(
                persistence=after.persistence, weather_history=after.yesterday,
                equal_blend=.5*(current[0]+current[1]), adaptive=chosen*current[0]+(1-chosen)*current[1]))
    data = pd.concat(rows,ignore_index=True)
    result=[]
    for q, samples in data.groupby('quantile'):
        loc, weight = block_draws(samples)
        y = samples.truth.to_numpy()
        scores = {model:samples[model].to_numpy() for model in ('persistence','weather_history','equal_blend','adaptive')}
        sims = {m:np.asarray(resampled_ap(y,s,(d[loc] for d in weight[::2]))) for m,s in scores.items()}
        for model, scores_m in scores.items():
            for base in ('persistence','weather_history'):
                if base==model:
                    continue
                lo,hi = np.quantile(sims[model]-sims[base],[.025,.975])
                ap=average_precision_score(y,scores_m)
                previous=average_precision_score(y,scores[base])
                result.append(dict(quantile=q,model=model,base=base,n=len(y),events=int(y.sum()),
                                   dates=samples.Date[y].nunique(), AP=ap,base_AP=previous,
                                   gain=ap-previous,lo95=lo,hi95=hi))
    out=pd.DataFrame(result)
    write_csv(pd.DataFrame(decisions),OUT/'持续性融合_历史选权.csv')
    write_csv(out,OUT/'持续性融合_AP日期块比较.csv')
    print(out.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
