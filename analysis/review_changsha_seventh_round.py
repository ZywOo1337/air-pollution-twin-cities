"""Verify matching station-days and compare the seventh-round peak and structure trials."""
from calibrate_changsha_upper_concentrations import (
    DEST, KEYS, RAW, REPORT, TEST_START, bootstrap_scores, json, np, pd, prepare,
)
from review_changsha_sixth_round import case_stats
from train_changsha_weather_optimization_v3 import CNY_TABLE

CAT=DEST/'seventh_round_catboost'
STRUCTURE=DEST/'seventh_round_structure'


def main():
    table=pd.read_csv(RAW/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    cat=pd.read_csv(CAT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    keys=[*KEYS,'state','custom_year','get_season']
    pd.testing.assert_frame_equal(table[keys],cat[keys],check_exact=True)
    np.testing.assert_array_equal(table.sixth_round,cat.decline_correction)
    table['catboost_upper_guarded']=cat.catboost_upper_guarded
    names=['sixth_round','catboost_upper_guarded','upper_calibration']
    if (STRUCTURE/'predictions.csv').is_file():
        structure=pd.read_csv(STRUCTURE/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
        pd.testing.assert_frame_equal(table[[*keys,'sixth_round']],structure[[*keys,'sixth_round']],check_exact=True)
        new=[name for name in ('structure_overall','structure_guarded') if name in structure]
        table=table.join(structure[new])
        names.extend(new)
    assert len(table)==7304 and table.Date.nunique()==731
    data,*_=prepare()
    train=data.Date.lt(TEST_START).to_numpy()
    pd.testing.assert_frame_equal(table[KEYS],data.loc[~train,KEYS].reset_index(drop=True),check_dtype=False)
    cutoff=np.quantile(data.CPM[train],.9)
    truth=table.CPM.to_numpy(dtype=float)
    lookup=data.set_index(['Site','Date']).CPM
    previous=pd.MultiIndex.from_arrays([table.Site,table.Date-pd.Timedelta(days=1)])
    lag=lookup.reindex(previous).to_numpy(dtype=float)
    if (RAW/'blend_predictions.csv').is_file():
        mixed=pd.read_csv(RAW/'blend_predictions.csv',parse_dates=['Date'],float_precision='round_trip')
        pd.testing.assert_frame_equal(table[[*keys,'sixth_round']],mixed[[*keys,'sixth_round']],check_exact=True)
        exact=json.loads((RAW/'complementary_blend.json').read_text('utf-8'))
        baseline=table.sixth_round.to_numpy()
        if exact['method']=='blend':
            general=table.structure_overall.to_numpy()-baseline
            if exact['protection']:
                general[~(np.isfinite(lag)&(lag < cutoff+20.))]=0.
            high_shift=table.catboost_upper_guarded.to_numpy()-baseline
            rebuilt=np.clip(baseline+general+exact['weight']*high_shift,0.,None)
        else:
            rebuilt=baseline
        np.testing.assert_array_equal(rebuilt,mixed.complementary_blend)
        table['complementary_blend']=mixed.complementary_blend
        names.append('complementary_blend')
    delta=truth-lag
    festival=pd.read_csv(CNY_TABLE,parse_dates=['CNY_date']).CNY_date
    near=pd.concat([festival+pd.Timedelta(days=i) for i in (-1,0,1)])
    holiday=table.Date.isin(near).to_numpy()
    high=truth>=cutoff
    fall=high & (delta< -30)
    guarded=table.catboost_upper_guarded.to_numpy()
    np.testing.assert_array_equal(guarded[fall],table.sixth_round.to_numpy()[fall])
    replay=json.loads((CAT/'replay_verification.json').read_text('utf-8'))
    assert replay['catboost_upper_guarded']['maximum_replay_difference'] <= 1e-10
    print('CatBoost native replay',replay,flush=True)
    scores=bootstrap_scores(table,names,cutoff)
    scores.to_csv(REPORT/'第七轮_统一验证表.csv',index=False,encoding='utf-8-sig')
    off=bootstrap_scores(table.loc[~holiday].reset_index(drop=True),names,cutoff)
    off.to_csv(REPORT/'第七轮_排除春节日期块复核.csv',index=False,encoding='utf-8-sig')
    labels={
        '高浓度骤升':high & (delta>70), '高浓度骤升_非春节邻日':high & (delta>70) & ~holiday,
        '高浓度骤降':fall, '非春节邻日P90以上':high & ~holiday,
        '非春节邻日实测150及以上':(truth>=150) & ~holiday, '实测200及以上':truth>=200,
    }
    events=pd.DataFrame([
        case_stats(table,mask,scope,model,reference='sixth_round')
        for scope,mask in labels.items() for model in names
    ])
    events.to_csv(REPORT/'第七轮_峰值与春节敏感性.csv',index=False,encoding='utf-8-sig')
    table.to_csv(RAW/'matched_predictions.csv',index=False,encoding='utf-8-sig')
    print(scores[scores.scope.isin(['全部','训练期P90以上'])].round(4).to_string(index=False),flush=True)
    print(events.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
