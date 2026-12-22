"""Verify the selected risk protection and compare it on the repeated historical dates."""
from optimize_changsha_adaptive_weights import (
    DEST, KEYS, RAW, REPORT, TEST_START, bootstrap_scores, json, np, pd, prepare,
)
from review_changsha_sixth_round import case_stats
from train_changsha_weather_optimization_v3 import CNY_TABLE

CAT=DEST/'eighth_round_catboost'


def replay(table,data,lag,cutoff):
    locked=json.loads((RAW/'locked_weights.json').read_text('utf-8'))
    assert locked['selection'].startswith('protect_')
    cfg=locked['parameters']
    calendar=pd.date_range(data.Date.min(),data.Date.max())
    regional=data.groupby('Date').CCO.median().reindex(calendar)
    co=np.log1p(regional.clip(lower=0)).diff().reindex(table.Date).to_numpy(np.float32)
    co_fall=np.maximum(0.,-np.nan_to_num(co).astype(float))
    base=table.sixth_round.to_numpy()
    structure=table.structure_overall.to_numpy()-base
    peak=table.catboost_upper_guarded.to_numpy()-base
    risk=(lag>=cutoff+20.)*np.maximum(
        np.clip(np.nan_to_num(lag-base)/45.,0.,1.),np.clip(co_fall/.22,0.,1.),
    )
    corrected=np.maximum(0.,base+structure-cfg['protection_strength']*risk*np.maximum(0.,structure)
                         +cfg['peak_adjustment_weight']*peak)
    np.testing.assert_allclose(corrected,table.adaptive_weights.to_numpy(),atol=1e-10,rtol=0)
    actual=table.complementary_blend.to_numpy()-corrected
    assert np.all(actual>=-1e-10)
    affected=actual>1e-10
    np.testing.assert_array_equal(affected & ~(lag>=cutoff+20.),False)
    print('与第七轮不同的站点日',int(affected.sum()),'对应日期',table.Date[affected].nunique(),flush=True)
    print('独立公式复算最大误差',np.max(np.abs(corrected-table.adaptive_weights)),flush=True)


def main():
    values=pd.read_csv(RAW/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    robust=pd.read_csv(CAT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    matching=[*KEYS,'state','custom_year','get_season','sixth_round','complementary_blend']
    pd.testing.assert_frame_equal(values[matching],robust[matching],check_exact=True)
    values['robust_overall']=robust.robust_overall
    cat_proof=json.loads((CAT/'replay_verification.json').read_text('utf-8'))
    print('原生 CatBoost 对照重放',cat_proof,flush=True)
    assert len(values)==7304 and values.Date.nunique()==731
    data,*_=prepare()
    before=data.Date.lt(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(values[KEYS],data.loc[~before,KEYS].reset_index(drop=True),check_dtype=False)
    cutoff=np.quantile(data.CPM[before],.9)
    lag_keys=pd.MultiIndex.from_arrays([values.Site,values.Date-pd.Timedelta(days=1)])
    lag=data.set_index(['Site','Date']).CPM.reindex(lag_keys).to_numpy(dtype=float)
    replay(values,data,lag,cutoff)
    names=['complementary_blend','adaptive_weights','robust_overall','sixth_round','catboost_upper_guarded']
    metrics=bootstrap_scores(values,names,cutoff)
    metrics.to_csv(REPORT/'第八轮_统一验证表.csv',index=False,encoding='utf-8-sig')
    holiday=pd.read_csv(CNY_TABLE,parse_dates=['CNY_date']).CNY_date
    near=pd.concat([holiday+pd.Timedelta(days=i) for i in (-1,0,1)])
    festival=values.Date.isin(near).to_numpy()
    off=bootstrap_scores(values[~festival].reset_index(drop=True),names,cutoff)
    off.to_csv(REPORT/'第八轮_排除春节邻日复核.csv',index=False,encoding='utf-8-sig')
    truth=values.CPM.to_numpy(dtype=float)
    delta=truth-lag
    is_high=truth>=cutoff
    cohorts={
        '高浓度骤升':is_high&(delta>70),
        '高浓度骤降':is_high&(delta< -30),
        '高浓度骤降_非春节邻日':is_high&(delta< -30)&~festival,
        '昨日高位且骤降':(lag>=cutoff+30.)&(delta< -30),
        '昨日高位且未骤降':(lag>=cutoff+30.)&(delta>=-30),
        '实测200及以上':truth>=200,
    }
    results=pd.DataFrame([
        case_stats(values,mask,scope,name,reference='complementary_blend')
        for scope,mask in cohorts.items() for name in names
    ])
    results.to_csv(REPORT/'第八轮_骤升回落与日期敏感性.csv',index=False,encoding='utf-8-sig')
    values.to_csv(RAW/'matched_predictions.csv',index=False,encoding='utf-8-sig')
    print(metrics[metrics.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(results[results.model.isin(['complementary_blend','adaptive_weights'])].round(5).to_string(index=False),flush=True)
    print(off[off.scope.eq('全部')&off.model.isin(['complementary_blend','adaptive_weights'])].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
