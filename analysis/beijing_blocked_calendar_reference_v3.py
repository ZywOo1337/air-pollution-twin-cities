"""Independent calendar/key oracle for the frozen historical-block design.

CPU only. No model fitting, prediction reading or production-fold helper calls.
"""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_model_training as raw
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/beijing_optimization_20261117/methods_review'
START,STOP=pd.Timestamp('2015-03-01'),pd.Timestamp('2025-02-28')

def array_sha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()

def distance_to(heldout):
    """Nearest held-out distance in integer calendar days, by searchsorted."""
    positions=np.flatnonzero(heldout)
    assert len(positions)>0
    days=np.arange(len(heldout));where=np.searchsorted(positions,days)
    right=positions[np.minimum(where,len(positions)-1)]
    left=positions[np.maximum(where-1,0)]
    return np.minimum(np.abs(right-days),np.abs(left-days))

def calendar_masks():
    calendar=pd.date_range(START,STOP,freq='D')
    month=(calendar.year-2015)*12+calendar.month-3
    year=calendar.year-(calendar.month<3).astype(int)-2015
    outer=np.asarray(month%5);inner=np.asarray((month+year)%3)
    assert len(calendar)==3653 and set(month)==set(range(120))
    masks={}
    for o in range(5):
        test=outer==o;train=distance_to(test)>14
        masks[(o,-1)]=(train,test)
        for i in range(3):
            validation=train&(inner==i)
            training=train&(distance_to(validation)>14)
            assert not np.any(training&validation)
            assert np.all(distance_to(validation)[training]>14)
            masks[(o,i)]=(training,validation)
    assert np.array_equal(sum(test.astype(int) for (o,i),(train,test) in masks.items() if i==-1),np.ones(len(calendar)))
    return calendar,outer,inner,masks

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data,_,_=raw.prepare()
    calendar,outer,inner,masks=calendar_masks()
    day=calendar.get_indexer(data.Date)
    assert (day>=0).all() and len(data)==127225
    cohorts={'PM':data.CPM.notna().to_numpy(),'O3':data.CO3.notna().to_numpy(),
        'paired':(data.CPM.notna()&data.CO3.notna()).to_numpy()}
    rows=[];heldout={}
    for cohort,valid in cohorts.items():
        seen=np.zeros(len(data),dtype=int)
        for (o,i),(calendar_train,calendar_test) in masks.items():
            train=valid&calendar_train[day];test=valid&calendar_test[day]
            tr=data.loc[train,'source_row'].to_numpy(dtype=np.int64)
            va=data.loc[test,'source_row'].to_numpy(dtype=np.int64)
            if i==-1:seen[test]+=1
            rows.append({'cohort':cohort,'outer_fold':o,'inner_fold':i,
                'n_train':len(tr),'n_validation':len(va),
                'train_source_rows_sha256':array_sha(tr),'validation_source_rows_sha256':array_sha(va),
                'train_calendar_days':int(calendar_train.sum()),'validation_calendar_days':int(calendar_test.sum()),
                'train_observed_dates':int(data.loc[train,'Date'].nunique()),
                'validation_observed_dates':int(data.loc[test,'Date'].nunique()),
                'minimum_calendar_gap':int(distance_to(calendar_test)[calendar_train].min()),
                'all_training_inside_outer_allowed':bool((~calendar_train|masks[(o,-1)][0]).all())})
        assert np.array_equal(seen,valid.astype(int))
        heldout[cohort]={'valid_rows':int(valid.sum()),'held_out_exactly_once':True}
    table=pd.DataFrame(rows)
    assert len(table)==60 and table.minimum_calendar_gap.gt(14).all()
    assert table.all_training_inside_outer_allowed.all()
    raw.save_json(OUT/'独立月块日历与逐键指纹.json',{
        'status':'passed','producer_sha256':raw.sha(__file__),'source_sha256':raw.sha(raw.SOURCE),
        'source_rows':len(data),'calendar_days':len(calendar),'calendar_start':str(START.date()),'calendar_stop':str(STOP.date()),
        'outer_assignment':'month_index_since_2015_03 mod5',
        'inner_assignment':'(month_index+researchyear_index_since_2015) mod3',
        'purge':'nearest heldout complete-calendar date >14 days; inner within outer allowed calendar',
        'distance_algorithm':'searchsorted nearest integer-calendar-day distance, no producer fold helpers',
        'outer_fold_calendar_sha256':array_sha(outer.astype(np.int64)),
        'inner_fold_calendar_sha256':array_sha(inner.astype(np.int64)),
        'cohorts':heldout,'masks':table.to_dict('records'),
        'model_fits':0,'OOF_predictions_read':False})
    table.to_csv(OUT/'独立月块日历与逐键指纹.csv',index=False,encoding='utf-8-sig')
    print(json.dumps({'status':'passed','masks':len(table),'cohorts':heldout,'minimum_calendar_gap':int(table.minimum_calendar_gap.min())},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
