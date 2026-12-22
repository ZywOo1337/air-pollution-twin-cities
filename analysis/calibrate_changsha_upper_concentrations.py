"""Calibrate the sixth-round forecasts with earlier, out-of-time station-day errors."""
from refine_changsha_decline_risk import (
    DEST, KEYS, OOF_YEARS, PAPER, RAW as SIXTH, TEST_START, YEARS, bootstrap_scores,
    decline_inputs, input_design, json, np, pd, prepare, states_at_cutoff,
    variants as decline_variants,
)
from calibrate_changsha_daily_dynamics import dates_in_year
from sklearn.linear_model import Ridge

RAW = DEST/'seventh_round'
REPORT = PAPER/'第七轮优化'


def frozen_earlier(data, features):
    fit_from = pd.Timestamp(OOF_YEARS[0],3,1)
    regional = np.full(len(data),np.nan)
    later = regional.copy()
    chosen = json.loads((SIXTH/'decline_correction.json').read_text('utf-8'))['selected']
    for year in OOF_YEARS:
        mask = dates_in_year(data, year)
        with np.load(SIXTH/f'base_oof_{year}.npz',allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['ids'],data.source_excel_row[mask].to_numpy())
            regional[mask] = saved['prediction']
    layout = decline_inputs(features,regional)
    y = data.CPM.to_numpy(dtype=float)
    lag = features.hist_CPM_lag1.to_numpy(dtype=float)
    benchmark = []
    for year in OOF_YEARS:
        origin = pd.Timestamp(year,3,1)
        historical = data.Date.lt(origin).to_numpy()
        train = historical & data.Date.ge(fit_from).to_numpy()
        valid = dates_in_year(data,year)
        if year==OOF_YEARS[0]:
            later[valid] = regional[valid]
        else:
            q90=np.quantile(y[historical],.9)
            prediction,_=decline_variants(data,layout,y,lag,train,valid,q90,chosen)
            later[valid]=prediction
        if year in YEARS:
            benchmark.append(np.sqrt(np.mean((later[valid]-y[valid])**2)))
    candidate = pd.read_csv(PAPER/'第六轮优化'/'第六轮_回落修正_候选.csv').set_index('candidate')
    np.testing.assert_allclose(np.mean(benchmark),candidate.loc[chosen,'RMSE'],atol=1e-8,rtol=0)
    print('已按原方案还原第六轮 2019–2022 逐年 RMSE', benchmark, flush=True)
    return later


def build_inputs(features, frozen):
    names = ['hist_CPM_lag1','pm_lag2','other_sites_pm_lag1','metro_CCO_daily_change',
             'metro_CNO2_daily_change','metro_CSO2_daily_change','city_CCO_relative_to_prior_week',
             'city_CSO2_relative_to_prior_week','metro_CCO_above_past3_mean','delta_Day_BLH',
             'delta_Day_RH','delta_Day_T2m','ws10','Day_BLH','Day_TP','cny_eve','cny_day0']
    out=features[names].astype(float).copy()
    out['forecast']=frozen
    out['change_estimated']=out.forecast-out.hist_CPM_lag1
    out['pm_prior_acceleration']=out.hist_CPM_lag1-out.pm_lag2
    out['cny_SO2_growth']=out.cny_eve*out.city_CSO2_relative_to_prior_week.clip(lower=0.)
    return out


def signal_fields(design, threshold):
    lower,upper=threshold
    base=design.forecast.to_numpy()
    lag=design.hist_CPM_lag1.to_numpy()
    clip=lambda v:np.clip(np.nan_to_num(v,nan=0.),0.,1.)
    high=clip((base-lower)/(upper-lower))
    rise_estimate=clip((base-lag+12)/48)
    co=design.metro_CCO_daily_change.to_numpy()
    gas_rise=np.maximum(clip((co+.02)/.22),clip((design.city_CCO_relative_to_prior_week.to_numpy()+.02)/.35))
    gas_rise=np.maximum(gas_rise,.50*clip(design.city_CSO2_relative_to_prior_week.to_numpy()/.60))
    previous_high=clip((lag-upper)/40.)
    decline=previous_high*clip((-co+.01)/.18)
    predicted_increase=clip((base-lag)/25.)
    return {
        'predicted_high':high,
        'rise_support':high*(.25+.75*np.maximum(gas_rise,rise_estimate))*(1-decline),
        'gas_support':high*gas_rise*(1-decline),
        'rising_forecast':high*predicted_increase,
        'rising_forecast_with_gas':high*predicted_increase*(.40+.60*gas_rise),
    }


def ridge_adjustment(data, design, y, fit, valid, threshold, weight_mode):
    lower,upper=threshold
    use=fit & design.forecast.ge(lower).to_numpy()
    rows=design.loc[use].to_numpy(dtype=float)
    validation=design.loc[valid].to_numpy(dtype=float)
    median=np.nanmedian(rows,axis=0)
    rows=np.where(np.isfinite(rows),rows,median)
    validation=np.where(np.isfinite(validation),validation,median)
    dates=data.Date[use]
    weights=1./dates.map(dates.value_counts()).to_numpy(dtype=float)
    delta=(y-design.hist_CPM_lag1.to_numpy())[use]
    weights*=np.where((y[use]>=upper)&(delta>45),weight_mode,1.)
    weights/=weights.mean()
    center=np.average(rows,axis=0,weights=weights)
    scale=np.sqrt(np.average((rows-center)**2,axis=0,weights=weights))
    scale[scale==0]=1.
    residual=y[use]-design.forecast[use].to_numpy()
    reg=Ridge(alpha=220.)
    reg.fit((rows-center)/scale,residual,sample_weight=weights)
    artifact=dict(
        columns=design.columns.tolist(), median=median.tolist(), scale=scale.tolist(), center=center.tolist(),
        intercept=float(reg.intercept_), coefficient=reg.coef_.tolist(), records=int(use.sum()),
        dates=int(dates.nunique()),
    )
    return reg.predict((validation-center)/scale),artifact


def predictions(data,design,y,fit,valid,threshold,selected=None):
    validation=design.loc[valid]
    baseline=validation.forecast.to_numpy()
    signals=signal_fields(validation,threshold)
    estimated={'sixth_round':baseline}
    record={}
    for gate, strength in signals.items():
        for amplitude in (4.,8.,12.):
            name=f'constant_{gate}_{amplitude:g}'
            estimated[name]=baseline+amplitude*strength
    for weight in (1.,2.):
        prefix=f'ridge{weight:g}_'
        if selected is not None and not selected.startswith(prefix):
            continue
        residual,artifact=ridge_adjustment(data,design,y,fit,valid,threshold,weight)
        for gate,strength in signals.items():
            for fraction in (.55,.85,1.):
                for direction, limit in [('positive',0.),('signed',-18.)]:
                    label=f'{prefix}{gate}_{direction}_{fraction:g}'
                    change=fraction*strength*np.clip(residual,limit,30.)
                    estimated[label]=np.maximum(0.,baseline+change)
                    record[label]=artifact
    if selected is not None:
        return estimated[selected],record.get(selected)
    return estimated


def evaluate(y,lag,estimate,dates,state,near_festival,threshold):
    error=estimate-y
    high=y>=threshold
    jump=y-lag
    ordinary_high=high & ~near_festival
    ordinary_rise=ordinary_high & (jump>70)
    rise=high & (jump>70)
    fall=high & (jump< -30)
    def by_date(keep):
        frame=pd.DataFrame({'date':dates[keep],'loss':np.abs(error[keep])})
        return frame.groupby('date').loss.mean().mean()
    return dict(
        RMSE=np.sqrt(np.mean(error**2)), MAE=np.abs(error).mean(),
        P90_RMSE=np.sqrt(np.mean(error[high]**2)), P90_bias=error[high].mean(),
        ordinary_P90_RMSE=np.sqrt(np.mean(error[ordinary_high]**2)),
        ordinary_rise_date_MAE=by_date(ordinary_rise), rise_date_MAE=by_date(rise),
        decline_date_MAE=by_date(fall),
        low1_bias=error[state==2].mean(),low2_bias=error[state==4].mean(),
    )


def choose_earlier(data,design,near_festival,y,lag):
    evidence=[]
    for year in YEARS:
        past=data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
        fit=past & design.forecast.notna().to_numpy()
        valid=dates_in_year(data,year)
        assert data.Date[fit].max()<data.Date[valid].min() and data.Date[valid].max()<TEST_START
        threshold=np.quantile(y[past],[.75,.9])
        states=states_at_cutoff(data,past)[valid]
        for model,value in predictions(data,design,y,fit,valid,threshold).items():
            output=evaluate(y[valid],lag[valid],value,data.Date[valid].to_numpy(),states,
                            near_festival[valid],threshold[1])
            evidence.append(dict(model=model,year=year,**output))
    records=pd.DataFrame(evidence)
    average=records.groupby('model').mean(numeric_only=True).drop(columns='year')
    # Equal weight per available year. A fold with no non-holiday surge contributes to the other metrics.
    average['rise_years']=records.groupby('model').ordinary_rise_date_MAE.count()
    assert average.rise_years.min()>=2
    average['selection_loss']=.65*average.ordinary_P90_RMSE+.35*average.ordinary_rise_date_MAE
    old=average.loc['sixth_round']
    valid=average[
        average.RMSE.le(old.RMSE+.06)&average.MAE.le(old.MAE+.08)
        &average.P90_RMSE.le(old.P90_RMSE+.45)
        &average.ordinary_P90_RMSE.le(old.ordinary_P90_RMSE)
        &average.decline_date_MAE.le(old.decline_date_MAE+.40)
        &average.low1_bias.abs().le(abs(old.low1_bias)+.15)
        &average.low2_bias.abs().le(abs(old.low2_bias)+.15)
    ]
    best=valid.sort_values(['selection_loss','RMSE']).index[0]
    return records,average,best


def main():
    RAW.mkdir(parents=True,exist_ok=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    data,weather,*_=prepare()
    _,_,feature_sets=input_design(data,weather)
    features=feature_sets[True][0]
    old_estimate=frozen_earlier(data,features)
    design=build_inputs(features,old_estimate)
    near_festival=features.cny_relative_day.abs().le(1).to_numpy()
    y=data.CPM.to_numpy(dtype=float)
    lag=features.hist_CPM_lag1.to_numpy(dtype=float)
    protocol=dict(
        years=YEARS, preceding_fold_predictions=OOF_YEARS,
        objective='65% non-Spring-Festival P90 RMSE and 35% date-balanced non-Festival sudden-rise MAE',
        guards='RMSE +0.06, MAE +0.08, P90 RMSE +0.45, decline date MAE +0.40, '
               'no increase in ordinary P90 RMSE, both Low bias magnitudes +0.15 relative to round six.',
        festival='Eve, first day and second day of Spring Festival.',
        revision='Initial historical comparisons rejected broad upward adjustments on the decline guard. '
                 'Add two soft gates requiring the forecast to exceed known prior-day PM.',
        identical_validation_dates='2023-03 to 2025-02, previously examined in development.',
    )
    (RAW/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    history,average,best=choose_earlier(data,design,near_festival,y,lag)
    history.to_csv(REPORT/'第七轮_分段校准_逐年选参.csv',index=False,encoding='utf-8-sig')
    average.to_csv(REPORT/'第七轮_分段校准_候选.csv',encoding='utf-8-sig')
    print('训练期锁定',best,flush=True)
    print(average.loc[['sixth_round',best]].round(4).to_string(),flush=True)
    past=data.Date.lt(TEST_START).to_numpy()
    valid=~past
    frame=pd.read_csv(SIXTH/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    frame=frame[[*KEYS,'state','custom_year','get_season','decline_correction']].rename(
        columns={'decline_correction':'sixth_round'},
    )
    assert len(frame)==valid.sum()==7304
    pd.testing.assert_frame_equal(frame[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    old_estimate[valid]=frame.sixth_round
    layout=build_inputs(features,old_estimate)
    fit=past & layout.forecast.notna().to_numpy()
    threshold=np.quantile(y[past],[.75,.9])
    prediction,artifact=predictions(data,layout,y,fit,valid,threshold,best)
    reproduced,_=predictions(data,layout,y,fit,valid,threshold,best)
    np.testing.assert_array_equal(prediction,reproduced)
    frame['upper_calibration']=prediction
    frame.to_csv(RAW/'predictions.csv',index=False,encoding='utf-8-sig')
    (RAW/'upper_calibration.json').write_text(json.dumps(dict(
        selection=best, thresholds=threshold.tolist(), fit=artifact, replay_max_error=0.,
    ),indent=2),encoding='utf-8')
    scores=bootstrap_scores(frame,['sixth_round','upper_calibration'],threshold[1])
    scores.to_csv(REPORT/'第七轮_分段校准_同样本验证.csv',index=False,encoding='utf-8-sig')
    for name in ['sixth_round','upper_calibration']:
        output=evaluate(y[valid],lag[valid],frame[name].to_numpy(),frame.Date.to_numpy(),
                        frame.state.to_numpy(),near_festival[valid],threshold[1])
        print(name,output,flush=True)


if __name__=='__main__':
    main()
