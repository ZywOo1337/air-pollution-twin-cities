"""Evaluate PM2.5 models under matched hourly weather-day alignment conventions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from audit_changsha_hourly_daily_rh_alignment import GRID, OUT, source_data
from changsha_paired_rh_solar import block_draws, summarize
from fit_changsha_four_context_threshold import KEYS, contexts
from model_changsha_pm25_ozone import (
    OUT as BASE, SOURCE, TEST_START, design_matrix, error_metrics, json, load_records,
    matrix, np, pd, write_csv, xgb,
)


DEST=OUT/'model'
DAY_CUTS={'local_day_00':0,'source_like_07':7,'utc_day_08':8}
WEATHER=['Day_T2m','Day_RH','Day_BLH','Day_SLP','ws10','wd10_sin','wd10_cos']


def centered_weather(data,ref,shift):
    matching=data[['Date','Lat','Lon']].assign(latitude=data.Lat.mul(4).round().div(4),
                                               longitude=data.Lon.mul(4).round().div(4),
                                               local=data.Date+pd.Timedelta(hours=23+shift))
    keys=[*GRID,'local']
    env=matching.merge(ref,on=keys,validate='many_to_one',how='left',sort=False)
    assert env.Date.equals(data.Date)
    assert env[['TC','hourly_RH','blh','SLP','u10','v10']].notna().all().all()
    angle=np.arctan2(-env.u10,-env.v10)
    return pd.DataFrame(dict(Day_T2m=env.TC,Day_RH=env.hourly_RH.clip(upper=100),Day_BLH=env.blh,Day_SLP=env.SLP,
                             ws10=np.hypot(env.u10,env.v10),wd10_sin=np.sin(angle),wd10_cos=np.cos(angle)))


def fit(name,data,x,columns,metadata):
    setting=dict(metadata['parameters'],nthread=2)
    train=data.Date.lt(TEST_START)
    fit=matrix(x,data.CPM,train,columns,2)
    hold=matrix(x,data.CPM,~train,columns,2)
    model=xgb.train(setting,fit,num_boost_round=metadata['selection']['rounds'])
    prediction=model.predict(hold)
    shap=model.predict(hold,pred_contribs=True)
    np.testing.assert_allclose(shap.sum(axis=1,dtype=float),prediction,rtol=2e-5,atol=.003)
    factors=[field for field in ['Day_RH','Day_SSR','CO3'] if field in columns]
    contributions=pd.DataFrame({field:shap[:,columns.index(field)] for field in factors})
    print(f'时窗模型已完成 {name}',flush=True)
    return name,prediction,contributions


def metrics(held, predictions):
    rows=[]
    for label,sub in [('全部',held),*((str(year),frame) for year,frame in held.groupby('custom_year'))]:
        idx=sub.index
        y=sub.CPM.to_numpy()
        loc,draws=block_draws(sub.reset_index(drop=True))
        n=draws@np.bincount(loc)
        tracked={}
        for name,p in predictions.items():
            diff=p[idx]-y
            tracked[name]=np.sqrt((draws@np.bincount(loc,weights=np.square(diff)))/n)
        for method,p in predictions.items():
            for baseline in ['raw_reduced','local_day_00']:
                gain=tracked[method]-tracked[baseline]
                lo,hi=np.quantile(gain,[.025,.975])
                old=error_metrics(y,predictions[baseline][idx])['RMSE']
                score=error_metrics(y,p[idx])
                rows.append(dict(period=label,model=method,baseline=baseline,delta_RMSE=score['RMSE']-old,
                                 lo95=lo,hi95=hi,**score))
    return pd.DataFrame(rows)


def main():
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument('--accum',type=Path)
    args=opts.parse_args()
    dest=DEST.with_name('model_with_accum') if args.accum else DEST
    dest.mkdir(parents=True,exist_ok=True)
    data=load_records(SOURCE)
    full,specs,_=design_matrix(data)
    calendar=[c for c in specs['weather_o3'] if c in ['doy_sin','doy_cos','elapsed_years','CO3'] or c.startswith('site_')]
    accumulated=['Day_SSR','Day_TP'] if args.accum else []
    columns=WEATHER+accumulated+calendar
    original=full[columns].copy()
    ref,_=source_data()
    settings=json.loads((BASE/'建模元数据.json').read_text('utf8'))['models']['weather_o3']
    levels={'raw_reduced':original}
    offsets=DAY_CUTS if not args.accum else {'local_day_00':0}
    for method,shift in offsets.items():
        inputs=centered_weather(data,ref,shift)
        if args.accum:
            scalar=pd.read_csv(args.accum,parse_dates=['Date'])
            scalar=scalar[scalar.window.eq('calendar_00_to_00')].copy()
            assert scalar.n_hour_endpoints.eq(24).all()
            grid=data[['Date']].assign(latitude=data.Lat.mul(4).round().div(4),
                                       longitude=data.Lon.mul(4).round().div(4))
            daily=grid.merge(scalar,on=['Date',*GRID],how='left',validate='many_to_one')
            assert daily.Date.equals(data.Date) and daily[['ssr_24h_total','tp_24h_total']].notna().all().all()
            inputs=inputs.assign(Day_SSR=daily.ssr_24h_total/1e6,Day_TP=daily.tp_24h_total*1000.)
        levels[method]=original.assign(**inputs).astype(np.float32)
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts=list(pool.map(lambda item:fit(item[0],data,item[1],columns,settings),levels.items()))
    keep=data.Date.ge(TEST_START)
    held=data.loc[keep,[*KEYS,'CPM','custom_year','get_season','Day_RH']].reset_index(drop=True)
    regimes=pd.read_csv(SOURCE.parent.parent/'changsha_four_states_threshold_20261130/四情景_逐站点日分组.csv',
                        parse_dates=['Date'])
    validate=regimes[regimes.period.eq('留出期')].reset_index(drop=True)
    pd.testing.assert_frame_equal(held[KEYS],validate[KEYS])
    held['state']=validate.state
    reconstructed=levels['local_day_00']
    same_day=data.assign(VC10=reconstructed.ws10*reconstructed.Day_BLH)
    held['state_local']=contexts(same_day,~keep.to_numpy())[keep.to_numpy()]
    windows=pd.read_csv(SOURCE.parent.parent/'changsha_four_states_threshold_20261130/followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    select=[('中湿',held.Day_RH.between(windows.left_rh_low,windows.left_rh_high)),
            ('高湿',held.Day_RH.between(windows.right_rh_low,100))]
    signs=[]
    for name,pred,attribution in parts:
        held[name]=pred
        for factor in attribution:
            held[f'{name}_{factor}_SHAP']=attribution[factor]
        for label,mask in select:
            subset=mask&held.state.eq(2)
            signs.append(dict(name=name,window=label,n=int(subset.sum()),dates=held.Date[subset].nunique(),
                              signed_RH_SHAP=float(attribution.Day_RH[subset].mean())))
    perf=metrics(held,{name:pred for name,pred,_ in parts})
    write_csv(perf,dest/'北京时间日界线_同键模型与区间.csv')
    write_csv(held,dest/'北京时间日界线_逐站点日预测与归因.csv')
    write_csv(pd.DataFrame(signs),dest/'北京时间日界线_固定窗口湿度归因.csv')
    if args.accum:
        contingency=held.groupby(['state','state_local']).size().rename('n').reset_index()
        assert contingency.n.sum()==len(held)
        write_csv(contingency,dest/'北京时间自然日_四情景重分配.csv')
        delta=[]
        for step,(name,_,attribution) in enumerate(parts,1):
            frame=held.copy()
            if name=='local_day_00':
                frame['state']=held.state_local
            frame=frame.assign(Day_RH=levels[name].Day_RH[keep].to_numpy(),
                               Day_SSR=levels[name].Day_SSR[keep].to_numpy())
            loc,draws=block_draws(frame)
            delta.append(summarize(frame,attribution[['Day_RH','Day_SSR']].to_numpy(),None,None,
                                   frame.Day_RH.to_numpy(),np.arange(0,101,10),'holdout',step,'RH10',loc,draws)
                         .assign(source=name))
        write_csv(pd.concat(delta,ignore_index=True),dest/'北京时间自然日_湿度辐射配对贡献.csv')
    (dest/'protocol.json').write_text(json.dumps(dict(
        aim='Hold the same station-day keys, model parameters and shared predictor count; replace all seven common weather columns together.',
        original_columns=columns,local_start_hours=DAY_CUTS,
        evaluation='2023-03 to 2025-02 chronological holdout, train dates strictly earlier by table date; same-day O3 included.',
        scope='Common native hourly coverage only. 07/08 windows contain hours in the next local calendar day.',
        accumulation=str(args.accum) if args.accum else None,
        interpretation='The known local-day/weather comparison identifies timing sensitivity, alongside residual archive/aggregation differences; not proof of original preprocessing.',
    ),ensure_ascii=False,indent=2),encoding='utf8')
    print(perf[perf.period.eq('全部')].round(4).to_string(index=False),flush=True)
    print(pd.DataFrame(signs).round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
