"""Fixed-route calendar ablation: aligned OOF scores and date-block intervals."""
from pathlib import Path
import hashlib
import json
from model_changsha_pm25_ozone import ROOT,SOURCE,load_records,write_csv
import evaluate_changsha_optimization_20261112 as science
from validate_changsha_models_extended import metrics
import numpy as np
import pandas as pd

BASE=ROOT/'outputs/changsha_optimization_20261112'
OUT=BASE/'春节消融'
KEYS=['source_excel_row','Site','Date']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    if (OUT/'春节消融评价元数据.json').exists():raise ValueError('Preserve completed evaluation.')
    meta=json.loads((OUT/'春节固定选择消融计算元数据.json').read_text(encoding='utf-8'))
    assert meta['completed_folds']==14 and meta['additional_inner_fits']==0
    for name,expected in meta['output_sha256'].items():assert sha(OUT/name)==expected
    source=load_records(SOURCE);reference=source[source.custom_year.between(2018,2024)].reset_index(drop=True)
    data=pd.read_csv(OUT/'OOF_春节固定选择消融_长表.csv',parse_dates=['Date'])
    dates=pd.read_csv(BASE/'春节日期_2015至2025_官方核对.csv',parse_dates=['CNY_date']).set_index('calendar_year').CNY_date
    cuts=science.thresholds(source)
    scores=[];intervals=[]
    for target in ['CPM','CO3']:
        frame=data[data.target.eq(target)].sort_values(['Date','Site']).reset_index(drop=True)
        pd.testing.assert_frame_equal(frame[KEYS],reference[KEYS],check_dtype=False)
        frame['outer_year']=frame.custom_year
        if target not in frame:frame[target]=reference[target].to_numpy()
        np.testing.assert_allclose(frame[target],reference[target],atol=0,rtol=0)
        frame=frame.merge(cuts[cuts.target.eq(target)].drop(columns='target'),on='outer_year',validate='many_to_one')
        relative=(frame.Date-frame.Date.dt.year.map(dates)).dt.days
        masks={'all':np.ones(len(frame),dtype=bool),'CNY_plus_minus7':relative.between(-7,7).to_numpy(),
               'outside_CNY_plus_minus7':(~relative.between(-7,7)).to_numpy(),
               'training_P90':frame[target].ge(frame.training_P90).to_numpy(),
               '20240208_20240211':frame.Date.between('2024-02-08','2024-02-11').to_numpy(),
               '20250128_20250129':frame.Date.between('2025-01-28','2025-01-29').to_numpy()}
        for season in ['春季','夏季','秋季','冬季']:masks[season]=frame.get_season.eq(season).to_numpy()
        for context,mask in masks.items():
            for route in ['global','season_gate']:
                for condition in ['with_CNY','no_CNY']:
                    column=f'pred_{route}_{condition}'
                    truth=frame.loc[mask,target].to_numpy(float);pred=frame.loc[mask,column].to_numpy(float)
                    scores.append({'target':target,'route':route,'condition':condition,'context':context,
                        'n_records':int(mask.sum()),'n_dates':frame.loc[mask,'Date'].nunique(),
                        **metrics(truth,pred)})
        # The complete context block universe is retained for every selected
        # subset, including empty CNY or P90 blocks. Both ablations share draws.
        columns={c:c for c in frame if c.startswith('pred_')}
        for days in [14,7,28]:
            for context in ['all','CNY_plus_minus7','outside_CNY_plus_minus7','training_P90']:
                mask=masks[context]
                blocks,fields=science.block_losses(frame,target,columns,days,mask)
                rng=np.random.default_rng(20261112+days+int(target=='CO3')*100)
                totals=np.zeros((2000,len(fields)),float)
                for _,stratum in blocks.groupby(['outer_year','get_season'],sort=True):
                    values=stratum[fields].to_numpy(float)
                    draw=rng.integers(0,len(values),size=(2000,len(values)))
                    totals+=values[draw].sum(axis=1)
                actual=blocks[fields].sum().to_numpy(float)
                for route in ['global','season_gate']:
                    b=fields.index(f'pred_{route}_no_CNY__square'); n=fields.index(f'pred_{route}_with_CNY__square')
                    denominator=totals[:,0];valid=denominator>0
                    draws=np.sqrt(totals[valid,b]/denominator[valid])-np.sqrt(totals[valid,n]/denominator[valid])
                    supported=blocks.n_records.gt(0).sum()>=5 and frame.loc[mask,'Date'].nunique()>=30 and valid.sum()>=1900
                    lo,hi=np.quantile(draws,[.025,.975]) if supported else (np.nan,np.nan)
                    intervals.append({'target':target,'route':route,'context':context,'block_days':days,'draws':2000,
                        'gain_no_CNY_minus_with_CNY':float(np.sqrt(actual[b]/actual[0])-np.sqrt(actual[n]/actual[0])),
                        'gain_lo95':lo,'gain_hi95':hi,'CI_supported':supported,'n_records':int(actual[0]),
                        'n_dates':frame.loc[mask,'Date'].nunique(),'n_complete_context_blocks':len(blocks),
                        'n_blocks_with_selected_records':int(blocks.n_records.gt(0).sum()),
                        'scope':'fixed routes/rounds; retrain removal, no reselection; fixed OOF evaluation CI'})
    write_csv(pd.DataFrame(scores),OUT/'春节消融_同键分层评分.csv')
    write_csv(pd.DataFrame(intervals),OUT/'春节消融_配对日期块区间.csv')
    (OUT/'春节消融评价元数据.json').write_text(json.dumps({'status':'complete','script_sha256':sha(__file__),
        'source_sha256':sha(SOURCE),'ablation_metadata_sha256':sha(OUT/'春节固定选择消融计算元数据.json'),
        'fixed_routes_no_reselection':True,'new_training_fits_in_evaluator':0,
        'output_sha256':{name:sha(OUT/name) for name in ['春节消融_同键分层评分.csv','春节消融_配对日期块区间.csv']}},
        ensure_ascii=False,indent=2),encoding='utf-8')
    print('CNY_ABLATION_EVALUATION_COMPLETE',len(scores),len(intervals),flush=True)


if __name__=='__main__':run()
