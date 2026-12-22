"""Evaluate frozen OOF predictions by the preserved reporting-state phase.

The phase is joined only as source metadata. It is never a model feature and
no concentrations are converted, models fitted, or primary predictions edited.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_evaluation_v2 as E
import pandas as pd
import numpy as np
BASE=ROOT/'outputs/beijing_optimization_20261117'
BLOCK=BASE/'blocked_interpolation'
REPORTS=BLOCK/'completed_context_reports'
FIELD='measurement_state_policy_period'
KEYS=['source_row','Date','Site']

def write_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.part')
    frame.to_csv(temp,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')
    temp.replace(path)

def source_metadata():
    frame=pd.read_parquet(E.SOURCE,columns=['Date','Site',FIELD,'CPM','CO3'])
    frame.Date=pd.to_datetime(frame.Date).dt.as_unit('ns')
    frame=frame.sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    frame.insert(0,'source_row',np.arange(len(frame),dtype=np.int64))
    assert len(frame)==127225 and not frame.duplicated(['Date','Site']).any() and frame[FIELD].notna().all()
    rows=[]
    for phase,z in frame.groupby(FIELD,sort=True):
        rows.append({FIELD:phase,'n_source_station_days':len(z),'n_calendar_dates':z.Date.nunique(),
            'date_first':z.Date.min(),'date_last':z.Date.max(),
            'n_PM25_observed':z.CPM.notna().sum(),'PM25_observed_mean':z.CPM.mean(),
            'n_O3_observed':z.CO3.notna().sum(),'O3_observed_mean':z.CO3.mean()})
    write_csv(pd.DataFrame(rows),REPORTS/'independent_source_measurement_policy_periods.csv')
    for file in [BASE/'modeling/protocol.json',BLOCK/'protocol.json']:
        p=E.read(file)
        assert all(FIELD not in c['features'] for c in p['contexts'])
    return frame[KEYS+[FIELD]]

def attach(frame,metadata):
    frame=frame.copy();frame.Date=pd.to_datetime(frame.Date).dt.as_unit('ns')
    assert not frame.duplicated(KEYS).any()
    frame=frame.drop(columns=[FIELD],errors='ignore')
    z=frame.merge(metadata,on=KEYS,how='left',validate='one_to_one',sort=False)
    assert len(z)==len(frame) and z[FIELD].notna().all()
    return z

def cohorts(f,task):
    if task=='buffered_month_interpolation':
        yield 'all_eligible_source',f
        yield 'research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)]
        pair=f.loc[f.CPM.notna()&f.CO3.notna()]
        yield 'paired_PM_O3_full_115891',pair
        yield 'paired_PM_O3_2018_2024_82991',pair.loc[pair.custom_year.between(2018,2024)]
    else:
        yield from E.cohort_frames(f,'unused')

def phase_metrics(frame,description,metadata):
    frame=attach(frame,metadata);rows=[];target=description['target'];task=description['task']
    for cohort,f in cohorts(frame,task):
        if not len(f):continue
        # Cohort labels describing a full pair apply to the subset with both targets valid.
        for phase,z in f.groupby(FIELD,sort=True):
            slices=[('all','all',z)]
            for scope,col in [('season','get_season'),('regime','Regime_code')]:
                if col in z:slices.extend((scope,str(k),q) for k,q in z.groupby(col,sort=True))
            for scope,group,q in slices:
                rows.append({**description,'cohort':cohort,FIELD:phase,'scope':scope,'group':group,
                    'n_dates':q.Date.nunique(),'date_first':q.Date.min(),'date_last':q.Date.max(),
                    'observed_mean':q[target].mean(),'predicted_mean':q.prediction.mean(),
                    **E.metrics(q[target],q.prediction)})
    return pd.DataFrame(rows)

def completed_contexts(metadata):
    p=E.read(BLOCK/'protocol.json');frames=[];bound={}
    for s in p['contexts']:
        gate=REPORTS/(s['context']+'_independent_audit.json')
        if not gate.exists():continue
        seal=E.read(gate);assert seal['status']=='passed' and seal['signature']==p['signature']
        for family in ['XGBoost',*(['Ridge'] if s['ridge_baseline'] else [])]:
            file=REPORTS/(s['context']+'_'+family+'_independent_OOF.parquet')
            f=pd.read_parquet(file)
            d={'task':'buffered_month_interpolation','route_id':'buffered_month_interpolation::'+s['context']+'::'+family,
                'context':s['context'],'family':family,'target':s['target'],'spec':s['spec'],'information_set':s['information_set']}
            frames.append(phase_metrics(f,d,metadata));bound[str(file.relative_to(BASE))]=E.sha(file)
    if frames:write_csv(pd.concat(frames,ignore_index=True),REPORTS/'independent_measurement_policy_period_metrics.csv')
    return bound

def formal_evaluation(folder,task,metadata):
    gate=folder/'independent_evaluation_complete.json';file=folder/'OOF_evaluation_long.parquet'
    if not gate.exists() or not file.exists():return None
    seal=E.read(gate);assert seal['status']=='passed'
    f=pd.read_parquet(file);frames=[]
    descriptor=['route_id','context','target','spec','information_set']
    descriptor += [c for c in ['family','origin','strategy'] if c in f]
    for _,z in f.groupby('route_id',sort=True):
        d={c:z[c].iloc[0] for c in descriptor};d['task']=task
        assert all(z[c].nunique()==1 for c in descriptor)
        frames.append(phase_metrics(z,d,metadata))
    write_csv(pd.concat(frames,ignore_index=True),folder/'measurement_policy_period_metrics.csv')
    return {'gate_sha256':E.sha(gate),'OOF_long_sha256':E.sha(file),'n_routes':len(frames)}

def current_signature():
    files=list(REPORTS.glob('*_independent_audit.json'))
    files += [p for p in [BASE/'evaluation/independent_evaluation_complete.json',BLOCK/'evaluation/independent_evaluation_complete.json'] if p.exists()]
    return tuple((str(p),E.sha(p)) for p in sorted(files))

def run(metadata):
    partial=completed_contexts(metadata)
    forward=formal_evaluation(BASE/'evaluation','forward_year_prediction',metadata)
    historical=formal_evaluation(BLOCK/'evaluation','buffered_month_interpolation',metadata)
    status={'status':'passed','metadata_only':True,'no_training_no_conversion_no_new_feature':True,
        'source_sha256':E.sha(E.SOURCE),'source_field':FIELD,'metadata_join_keys':KEYS,
        'completed_context_prediction_bindings':partial,'formal_forward':forward,'formal_historical':historical,
        'evaluation_script_sha256':E.sha(__file__)}
    E.save(REPORTS/'independent_measurement_policy_evaluation_status.json',status)
    print('MEASUREMENT_POLICY_EVALUATED',len(partial),'completed context routes','formal_forward',bool(forward),'formal_historical',bool(historical),flush=True)
    return bool(forward) and bool(historical)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--watch',action='store_true');a=ap.parse_args()
    metadata=source_metadata();previous=None
    while True:
        signature=current_signature()
        if signature!=previous:
            complete=run(metadata);previous=signature
            if complete:break
        if not a.watch:break
        time.sleep(20)
