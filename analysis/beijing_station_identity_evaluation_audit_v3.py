"""Read-only independent reconstruction of the station-encoding score tables."""
from pathlib import Path
import sys,json,hashlib,datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'
KEYS=['source_row','Date','Site']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def subset(f,scope,group):
    if scope=='all':return f
    if scope=='research_year':return f.loc[f.custom_year.eq(int(group))]
    if scope=='season':return f.loc[f.get_season.eq(group)]
    u=f.loc[~f.original70_seen_in_training]
    if scope=='original70_unseen_test':return u
    if scope=='original70_unseen_identity_status':
        return u.loc[u.canonical53_seen_in_training.eq(group=='inherited_606')]
    if scope=='original70_unseen_season':return u.loc[u.get_season.eq(group)]
    raise ValueError((scope,group))

def metrics(y,p):
    y=np.asarray(y,dtype=np.float64);p=np.asarray(p,dtype=np.float64);e=p-y
    return dict(n=len(y),RMSE=np.sqrt(np.mean(e*e)),MAE=np.mean(np.abs(e)),
        R2=1-np.sum(e*e)/np.sum((y-y.mean())**2),bias=np.mean(e),nonpositive_predictions=np.count_nonzero(p<=0))

def independently_reconstruct_CI(f,target,days):
    # A Python datetime oracle for the integer researchyear/season/block keys.
    dates=f.Date.dt.date.to_numpy();unique={}
    for d in set(dates):
        year=d.year-(d.month<=2);s=((d.month-3)%12)//3
        start=datetime.date(year,(3,6,9,12)[s],1)
        unique[d]=(year,s,(d-start).days//days)
    catalog=sorted({unique[d] for d in dates});indices={v:i for i,v in enumerate(catalog)}
    row=np.fromiter((indices[unique[d]] for d in dates),dtype=np.int64,count=len(f))
    n=len(catalog);rng=np.random.default_rng(20261117)
    weights=np.zeros((2000,n),dtype=np.int16)
    strata=sorted({v[:2] for v in catalog})
    for s in strata:
        cols=np.array([i for i,v in enumerate(catalog) if v[:2]==s])
        weights[:,cols]=rng.multinomial(len(cols),np.full(len(cols),1/len(cols)),size=2000)
    y=f[target].to_numpy(np.float64);a=f.reference.to_numpy(np.float64);b=f.new.to_numpy(np.float64)
    sums=np.stack([np.bincount(row,weights=v,minlength=n) for v in
        [np.ones(len(f)),np.square(a-y),np.square(b-y),np.abs(a-y),np.abs(b-y)]],axis=1)
    draw=weights@sums
    rmse=np.sqrt(draw[:,1]/draw[:,0])-np.sqrt(draw[:,2]/draw[:,0]);mae=(draw[:,3]-draw[:,4])/draw[:,0]
    rlo,rhi=np.quantile(rmse,[.025,.975]);mlo,mhi=np.quantile(mae,[.025,.975])
    return dict(n=len(f),n_dates=len(unique),n_blocks=n,repeats=2000,block_days=days,
        RMSE_reference=np.sqrt(np.mean((a-y)**2)),RMSE_new=np.sqrt(np.mean((b-y)**2)),
        RMSE_gain=np.sqrt(np.mean((a-y)**2))-np.sqrt(np.mean((b-y)**2)),
        RMSE_gain_lo95=rlo,RMSE_gain_hi95=rhi,MAE_gain=np.mean(np.abs(a-y))-np.mean(np.abs(b-y)),
        MAE_gain_lo95=mlo,MAE_gain_hi95=mhi,bias_reference=np.mean(a-y),bias_new=np.mean(b-y))

def main():
    evaluation=read(OUT/'evaluation_complete.json');audit=read(OUT/'independent_audit.json');protocol=read(OUT/'protocol.json')
    assert evaluation['status']==audit['status']=='passed'
    assert evaluation['protocol_signature']==audit['protocol_signature']==protocol['signature']
    assert evaluation['independent_native_model_audit_sha256']==sha(OUT/'independent_audit.json')
    assert sha(OUT/'protocol.json')==evaluation['protocol_sha256']
    assert sha(OUT/'metrics_all_groups.csv')==evaluation['metrics_sha256']
    assert sha(OUT/'paired_gain_CI.csv')==evaluation['paired_gain_CI_sha256']
    before={name:sha(OUT/name) for name in ['protocol.json','identity_protocol.json','independent_audit.json',
        'evaluation_complete.json','metrics_all_groups.csv','paired_gain_CI.csv']}
    for path,digest in evaluation['prediction_and_split_bindings'].items():assert sha(ROOT/path)==digest
    pairs={}
    for entry in evaluation['paired_prediction_outputs']:
        target=entry['target'];path=ROOT/entry['path'];assert sha(path)==entry['sha256']
        f=pd.read_parquet(path);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
        expected=[]
        for task in protocol['tasks']:
            if task['target']!=target:continue
            a=pd.read_parquet(Path(task['reference_folder'])/'predictions.parquet')
            b=pd.read_parquet(Path(task['output_folder'])/'predictions.parquet')
            piece=a[KEYS+['custom_year','get_season','CPM','CO3','outer_year']].copy()
            piece['reference']=a.prediction.to_numpy();piece['new']=b.prediction.to_numpy();expected.append(piece)
        expected=pd.concat(expected,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        expected.Date=pd.to_datetime(expected.Date).dt.as_unit('ns')
        pd.testing.assert_frame_equal(f[expected.columns],expected,check_exact=True)
        assert len(f)==entry['n'] and f.source_row.is_unique
        pairs[target]=f
    mt=pd.read_csv(OUT/'metrics_all_groups.csv',dtype={'group':str})
    ci=pd.read_csv(OUT/'paired_gain_CI.csv',dtype={'group':str})
    assert len(mt)==64 and len(ci)==96
    max_metric=max_ci=0.
    for v in mt.itertuples():
        f=subset(pairs[v.target],v.scope,v.group);p=f.reference if v.encoding=='original70' else f.new
        values=metrics(f[v.target],p)
        assert f.Date.nunique()==v.n_dates
        for key,value in values.items():
            err=abs(float(value)-float(getattr(v,key)));assert err<2e-8,(v.target,v.scope,v.group,key,err)
            max_metric=max(max_metric,err)
    for i,v in enumerate(ci.itertuples()):
        values=independently_reconstruct_CI(subset(pairs[v.target],v.scope,v.group),v.target,int(v.block_days))
        for key,value in values.items():
            err=abs(float(value)-float(getattr(v,key)));assert err<2e-8,(v.target,v.scope,v.group,v.block_days,key,err)
            max_ci=max(max_ci,err)
        if i%12==0:print('IDENTITY_SCORE_CI_AUDIT',i+1,'of',len(ci),flush=True)
    for name,digest in before.items():assert sha(OUT/name)==digest
    result=dict(status='passed',protocol_signature=protocol['signature'],auditor_sha256=sha(Path(__file__)),
        source_and_output_sha256=before,metric_rows_independently_recomputed=64,
        paired_interval_rows_independently_recomputed=96,draws_per_interval=2000,date_block_days=[7,14,28],
        metric_max_absolute_error=max_metric,interval_max_absolute_error=max_ci,
        independent_date_block_implementation='Python datetime labels and sorted tuple strata; independent bincount sums and direct multinomial draws.',
        native_model_replays_bound_to_prior_audit=14,no_model_fits=True,no_new_route_or_rule=True)
    (OUT/'evaluation_read_only_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
