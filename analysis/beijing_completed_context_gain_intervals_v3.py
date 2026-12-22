"""Incremental, independently sealed same-task gains for completed contexts.

This never trains or selects models. It applies the already specified paired
whole-date interval procedure to independently replayed completed OOF routes.
The formal all-context audit remains a separate completion requirement.
"""
from pathlib import Path
import sys,json,hashlib,argparse,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_evaluation_v2 as E
import beijing_blocked_evaluation_v3 as B
import pandas as pd
import numpy as np
REPORTS=B.BLOCK/'completed_context_reports'
CACHE=REPORTS/'paired_interval_cache'

def write_csv(f,path):
    tmp=path.with_suffix(path.suffix+'.part')
    f.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(path)

def audited_routes(p):
    routes={};descriptions={};bindings={}
    source=pd.read_parquet(E.SOURCE,columns=['Date','Site','CPM','CO3']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    source.Date=pd.to_datetime(source.Date).dt.as_unit('ns');source.insert(0,'source_row',np.arange(len(source),dtype=np.int64))
    for s in p['contexts']:
        gate=REPORTS/(s['context']+'_independent_audit.json')
        if not gate.exists():continue
        seal=E.read(gate)
        assert seal['status']=='passed' and seal['signature']==p['signature']
        assert seal['evaluation_script_sha256']==E.sha(B.__file__)
        for name,digest in seal['model_seal_hashes'].items():assert E.sha(B.BLOCK/name)==digest
        for family in ['XGBoost',*(['Ridge'] if s['ridge_baseline'] else [])]:
            file=REPORTS/(s['context']+'_'+family+'_independent_OOF.parquet')
            f=pd.read_parquet(file);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
            assert f.source_row.is_unique and not f.duplicated(['Date','Site']).any()
            truth=source.iloc[f.source_row].reset_index(drop=True)
            pd.testing.assert_frame_equal(f[E.KEYS].reset_index(drop=True),truth[E.KEYS],check_exact=True)
            for target in ['CPM','CO3']:np.testing.assert_allclose(f[target],truth[target],rtol=0,atol=0,equal_nan=True)
            key=B.route(s['context'],family);routes[key]=f
            descriptions[key]={'context':s['context'],'family':family,'target':s['target'],'spec':s['spec']}
            bindings[key]={'audited_OOF_sha256':E.sha(file),'audit_gate_sha256':E.sha(gate)}
    return routes,descriptions,bindings

def run():
    p=E.read(B.BLOCK/'protocol.json');routes,desc,bindings=audited_routes(p)
    CACHE.mkdir(exist_ok=True);combined=[];ready=[]
    for c in B.planned_contrasts():
        ref,new=c['reference_route'],c['new_route']
        if ref not in routes or new not in routes:continue
        binding={'signature':p['signature'],'reference':bindings[ref],'new':bindings[new],
            'procedure_forward_source_sha256':E.sha(E.__file__),'procedure_blocked_source_sha256':E.sha(B.__file__),
            'incremental_evaluation_source_sha256':E.sha(__file__),'repeats':E.REPEATS,'block_days':[14,7,28]}
        name=hashlib.sha256((ref+'|'+new).encode()).hexdigest()[:16]
        path=CACHE/(name+'.json')
        if path.exists() and E.read(path)['binding']==binding:
            rows=E.read(path)['rows']
        else:
            a,b=routes[ref],routes[new];target=desc[new]['target'];assert desc[ref]['target']==target
            f=a.drop(columns=['prediction']).merge(b[E.KEYS+['prediction']],on=E.KEYS,validate='one_to_one').rename(columns={'prediction':'new'})
            f=f.merge(a[E.KEYS+['prediction']].rename(columns={'prediction':'reference'}),on=E.KEYS,validate='one_to_one')
            is_pair=len(f)==115891
            assert len(f)==(115891 if is_pair else 118344 if target=='CPM' else 117657)
            cohorts=[('paired_PM_O3_full_115891' if is_pair else 'all_eligible_source',f),
                ('paired_PM_O3_2018_2024_82991' if is_pair else 'research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)])]
            rows=[]
            for cohort,z in cohorts:
                groups=list(B.groups(z))
                if 'chemical' in ref or 'chemical' in new:groups += [('gas_complete',str(state),q) for state,q in z.groupby('gas_complete')]
                for scope,group,q in groups:
                    for days in [14,7,28]:rows.append({**c,'task':B.TASK,'target':target,'cohort':cohort,
                        'scope':scope,'group':group,**E.paired_ci(q,target,days)})
            E.save(path,{'binding':binding,'rows':rows})
            print('INCREMENTAL_PAIRED_INTERVALS',c['contrast'],target,len(f),flush=True)
        combined.extend(rows);ready.append(c)
    if combined:write_csv(pd.DataFrame(combined),REPORTS/'paired_gain_CI_completed_contexts.csv')
    E.save(REPORTS/'paired_gain_CI_completed_contexts_status.json',{'status':'passed','task':B.TASK,
        'signature':p['signature'],'n_routes_independently_audited':len(routes),'n_available_predeclared_contrasts':len(ready),
        'n_interval_rows':len(combined),'ready_contrasts':ready,'all_routes_required_for_formal_final_audit':True,
        'fixed_OOF_prediction_uncertainty_not_model_refit_uncertainty':True,'repeats':E.REPEATS,'block_days':[14,7,28],
        'no_training_or_CUDA_started':True,'source_sha256':E.sha(E.SOURCE),'route_prediction_bindings':bindings,
        'evaluation_script_sha256':E.sha(__file__)})
    return len(ready)==len(B.planned_contrasts())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');a=parser.parse_args()
    forward=E.read(E.OUT/'independent_evaluation_complete.json');assert forward['status']=='passed'
    previous=None
    while True:
        state=tuple((str(p),E.sha(p)) for p in sorted(REPORTS.glob('*_independent_audit.json')))
        if state!=previous:
            complete=run();previous=state
            if complete:break
        if not a.watch:break
        time.sleep(20)
