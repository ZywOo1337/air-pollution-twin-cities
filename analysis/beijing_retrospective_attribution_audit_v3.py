"""Read-only raw-feature to grouped-SHAP verification and attribution shares."""
from pathlib import Path
import sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
BLOCK=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
SHAP=ROOT/'outputs/beijing_optimization_20261117/retrospective_explanations'
OUT=BLOCK/'completed_context_reports'
CONTROL={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
CHEM={'CCO','CNO2','CSO2','CO3'}
KEYS=['source_row','Date','Site']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    path=Path(p);tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def csv(f,p):
    path=Path(p);tmp=path.with_suffix(path.suffix+'.part');f.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(path)
def kind(name,columns):
    if name in CONTROL:return 'control'
    if set(columns)&CHEM:
        assert set(columns)<=CHEM;return 'chemical'
    return 'weather'

def audit_ready():
    OUT.mkdir(exist_ok=True);p=read(BLOCK/'protocol.json');all_shares=[];all_groups=[];done=[];expected=0
    formal=BLOCK/'evaluation/independent_evaluation_complete.json'
    formal_oof=BLOCK/'evaluation/OOF_evaluation_long.parquet'
    formal_available=formal.exists()
    if formal_available:
        report=read(formal)
        assert report['status']=='passed' and report['signature']==p['signature']
        assert report['contexts']==9 and report['XGBoost_models']==45 and report['Ridge_models']==15
        formal_binding={'native_formal_model_audit_sha256':sha(formal),'native_formal_OOF_sha256':sha(formal_oof)}
    controls=next(s['features'] for s in p['contexts'] if s['context']=='CPM__calendar_site_only')
    for s in p['contexts']:
        if not any(kind(g,cols)=='weather' for g,cols in s['groups'].items()):continue
        expected+=1;context=s['context'];native=OUT/(context+'_independent_audit.json')
        seals=[SHAP/'folds'/str(o)/context/'complete.json' for o in p['outer_folds']]
        if (not formal_available and not native.exists()) or not all(z.exists() for z in seals):continue
        if formal_available:binding=formal_binding
        else:
            nreport=read(native);assert nreport['status']=='passed' and nreport['signature']==p['signature']
            binding={'native_model_audit_sha256':sha(native)}
        fingerprint={**binding,'SHAP_seal_sha256':{str(z.relative_to(SHAP)):sha(z) for z in seals}}
        reportfile=OUT/(context+'_independent_attribution_audit.json')
        sharefile=OUT/(context+'_independent_attribution_shares.csv');groupfile=OUT/(context+'_independent_group_importance.csv')
        if reportfile.exists() and read(reportfile)['fingerprint']==fingerprint:
            all_shares.append(pd.read_csv(sharefile));all_groups.append(pd.read_csv(groupfile));done.append(context);continue
        assert sorted(c for g,cols in s['groups'].items() if g in CONTROL for c in cols)==sorted(controls)
        pieces=[];max_group=0.;max_add=0.;n_folds=0
        for outer,seal in zip(p['outer_folds'],seals):
            dest=seal.parent;meta=read(seal);parent=BLOCK/'outer'/str(outer)/context
            model=read(parent/'complete.json');assert model['signature']==p['signature']
            for name,digest in meta['files'].items():assert sha(dest/name)==digest
            identity=meta['identity']
            assert identity['model_sha256']==model['files']['model.ubj']
            assert identity['prediction_sha256']==model['files']['predictions.parquet']
            assert identity['selection_sha256']==model['files']['selection.json']
            assert identity['parent_protocol_sha256']==sha(BLOCK/'protocol.json')
            grouped=pd.read_parquet(dest/'grouped_shap.parquet');raw=pd.read_parquet(dest/'feature_shap.parquet')
            actual=pd.read_parquet(parent/'predictions.parquet')
            pd.testing.assert_frame_equal(grouped[KEYS],actual[KEYS],check_exact=True)
            pd.testing.assert_frame_equal(raw[KEYS],grouped[KEYS],check_exact=True)
            assert grouped.context.eq(context).all() and grouped.fold_id.eq(outer).all()
            assert len(grouped)==meta['n']
            for name,columns in s['groups'].items():
                independent=raw[['SHAP__'+f for f in columns]].to_numpy(dtype=float).sum(axis=1)
                error=float(np.max(np.abs(independent-grouped[name].to_numpy(dtype=float))));max_group=max(max_group,error)
                assert error<1e-8
            err=float(np.max(np.abs(grouped[list(s['groups'])].sum(axis=1)+grouped.baseline_prediction-grouped.prediction)))
            max_add=max(max_add,err);assert err<.005
            assert np.max(np.abs(grouped.prediction-actual.prediction))<.005
            pieces.append(grouped);n_folds+=1
        f=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
        assert f.source_row.is_unique
        if formal_available:
            native_oof=pd.read_parquet(formal_oof,columns=KEYS+['CPM','CO3','prediction','custom_year','get_season','Regime_code'],
                filters=[('route_id','=',p['task']+'::'+context+'::XGBoost')])
            native_oof=native_oof.sort_values('source_row').reset_index(drop=True)
        else:native_oof=pd.read_parquet(OUT/(context+'_XGBoost_independent_OOF.parquet'))
        pd.testing.assert_frame_equal(f[KEYS],native_oof[KEYS],check_exact=True)
        for target in ['CPM','CO3']:
            np.testing.assert_allclose(f[target],native_oof[target],rtol=0,atol=0,equal_nan=True)
        for field in ['custom_year','get_season','Regime_code']:
            np.testing.assert_array_equal(f[field],native_oof[field])
        assert np.max(np.abs(f.prediction-native_oof.prediction))<.005
        pair=f.loc[f.CPM.notna()&f.CO3.notna()]
        assert len(pair)==115891
        cohorts=[('all_eligible_source',f),('research_years_2018_2024_common',f.loc[f.custom_year.between(2018,2024)]),
            ('paired_PM_O3_full_115891',pair),('paired_PM_O3_2018_2024_82991',pair.loc[pair.custom_year.between(2018,2024)])]
        shares=[];groups=[]
        for cohort,z in cohorts:
            a=np.abs(z[list(s['groups'])].to_numpy(dtype=float)).mean(axis=0);total=float(a.sum())
            by={k:float(sum(a[i] for i,g in enumerate(s['groups']) if kind(g,s['groups'][g])==k)) for k in ['weather','chemical','control']}
            site=float(a[list(s['groups']).index('站点')]);time_part=by['control']-site
            shares.append({'task':p['task'],'context':context,'target':s['target'],'cohort':cohort,'n':len(z),
                'n_dates':z.Date.nunique(),'n_groups':len(s['groups']),'sum_mean_abs_all_groups':total,
                'weather_sum_mean_abs':by['weather'],'chemical_sum_mean_abs':by['chemical'],'control_sum_mean_abs':by['control'],
                'weather_pct':100*by['weather']/total,'chemical_pct':100*by['chemical']/total,'control_pct':100*by['control']/total,
                'site_pct':100*site/total,'time_without_site_pct':100*time_part/total,
                'definition':'share of sum of mean absolute signed grouped SHAP; excludes expected value; not concentration or explained-variance share'})
            for i,g in enumerate(s['groups']):groups.append({'task':p['task'],'context':context,'target':s['target'],'cohort':cohort,
                'n':len(z),'group':g,'kind':kind(g,s['groups'][g]),'mean_abs_SHAP':a[i],
                'share_all_groups_pct':100*a[i]/total})
        table=pd.DataFrame(shares);detail=pd.DataFrame(groups)
        csv(table,sharefile);csv(detail,groupfile)
        save(reportfile,{'status':'passed','task':p['task'],'signature':p['signature'],'context':context,
            'fingerprint':fingerprint,'n_folds':n_folds,'all_OOF_n':len(f),'paired_OOF_n':len(pair),
            'raw_feature_SHAP_group_sums_verified':True,'maximum_group_sum_error':max_group,'maximum_additivity_error':max_add,
            'evaluation_script_sha256':sha(__file__),'all_model_predictions_previously_native_CPU_replayed':True})
        all_shares.append(table);all_groups.append(detail);done.append(context)
        print('INDEPENDENT_ATTRIBUTION_SHARES',context,len(f),flush=True)
    if all_shares:
        csv(pd.concat(all_shares,ignore_index=True),OUT/'independent_attribution_shares.csv')
        csv(pd.concat(all_groups,ignore_index=True),OUT/'independent_group_importance.csv')
    save(OUT/'independent_attribution_audit_status.json',{'status':'passed','task':p['task'],'signature':p['signature'],
        'complete_weather_contexts':done,'n_complete_weather_contexts':len(done),'n_expected_weather_contexts':expected,
        'all_weather_contexts_complete':len(done)==expected,'no_GPU_or_model_fit_started':True})
    return len(done),expected

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');a=parser.parse_args()
    while True:
        done,total=audit_ready()
        if not a.watch or done==total:break
        time.sleep(30)
