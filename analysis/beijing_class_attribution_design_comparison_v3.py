"""Compare attribution ranks on identical station-day keys, without refitting."""
from pathlib import Path
import sys,json,hashlib,argparse,time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
BLOCK=ROOT/'outputs/beijing_optimization_20261117/blocked_interpolation'
HIST=ROOT/'outputs/beijing_optimization_20261117/retrospective_explanations'
FORWARD=ROOT/'outputs/beijing_analysis_20261116/explanations'
OUT=BLOCK/'evaluation/attribution_design_sensitivity'
CONTROL={'站点','长期时间趋势','年内季节周期','春节相位','周内周期'}
KEYS=['source_row','Date','Site'];TARGETS=['CPM','CO3']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,value):
    tmp=path.with_suffix(path.suffix+'.part');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def csv(f,name):
    path=OUT/name;tmp=path.with_suffix(path.suffix+'.part');f.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(path)

def historical(s,p):
    pieces=[];hashes={}
    for fold in p['outer_folds']:
        folder=HIST/'folds'/str(fold)/s['context'];seal=read(folder/'complete.json')
        parent=BLOCK/'outer'/str(fold)/s['context'];m=read(parent/'complete.json')
        assert seal['identity']['model_sha256']==m['files']['model.ubj']
        assert seal['identity']['prediction_sha256']==m['files']['predictions.parquet']
        assert seal['identity']['parent_protocol_sha256']==sha(BLOCK/'protocol.json')
        fpath=folder/'grouped_shap.parquet';assert sha(fpath)==seal['files']['grouped_shap.parquet']
        pieces.append(pd.read_parquet(fpath));hashes[str(fpath)]=sha(fpath)
    f=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert f.source_row.is_unique
    return f,hashes

def common(f):
    return f.loc[f.custom_year.between(2018,2024)&f.CPM.notna()&f.CO3.notna()].sort_values('source_row').reset_index(drop=True)

def group_values(f,groups):
    a=np.abs(f[groups].to_numpy(dtype=float)).mean(axis=0)
    signed=f[groups].to_numpy(dtype=float).mean(axis=0)
    order=np.lexsort((np.arange(len(groups)),-a));ranks=np.zeros(len(groups),dtype=int);ranks[order]=np.arange(1,len(groups)+1)
    return a,signed,ranks,order

def main():
    OUT.mkdir(parents=True,exist_ok=True);p=read(BLOCK/'protocol.json')
    oldp=read(ROOT/'outputs/beijing_analysis_20261116/modeling/protocol.json')
    tops=[];similarities=[];values=[];mix=[];mix_values=[];provenance={}
    for target in TARGETS:
        s=next(s for s in p['contexts'] if s['target']==target and s['spec']=='weather' and s['information_set']=='shared39')
        oldsetting=next(s for s in oldp['settings'] if s['target']==target and s['spec']=='weather')
        groups=[g for g in oldsetting['groups'] if g not in CONTROL]
        assert len(groups)==21 and set(s['groups'])==set(oldsetting['groups'])
        assert set(s['features'])==set(oldsetting['features'])
        hist,hashes=historical(s,p);fullpair=hist.loc[hist.CPM.notna()&hist.CO3.notna()].copy()
        new=common(hist);oldpath=FORWARD/f'OOF_grouped_SHAP_{target}__weather_xgb_global.parquet'
        old=common(pd.read_parquet(oldpath));assert len(new)==len(old)==82991
        assert len(fullpair)==115891
        pd.testing.assert_frame_equal(old[KEYS],new[KEYS],check_exact=True)
        np.testing.assert_array_equal(old.Regime_code,new.Regime_code)
        for name in ['CPM','CO3']:np.testing.assert_allclose(old[name],new[name],atol=0,rtol=0)
        provenance[target]={'old_file':str(oldpath),'old_sha256':sha(oldpath),'new_fold_sha256':hashes,
            'same_common_keys':len(old),'historical_full_paired_keys':len(fullpair),
            'old_task':'forward_year_CPU_models','new_task':'buffered_month_interpolation_CUDA_models',
            'feature_information_set':'same39 non-site variables plus same70 station indicators',
            'design_changes_not_factorially_separated':['training time support and validation task','candidate child grid and round budget','training backend and fitted models']}
        for code,npart in new.groupby('Regime_code',sort=True):
            opart=old.loc[old.Regime_code.eq(code)];fpart=fullpair.loc[fullpair.Regime_code.eq(code)]
            pd.testing.assert_frame_equal(opart[KEYS].reset_index(drop=True),npart[KEYS].reset_index(drop=True),check_exact=True)
            oa,os,orr,oo=group_values(opart,groups);na,ns,nrr,no=group_values(npart,groups);fa,fs,frr,fo=group_values(fpart,groups)
            oldtop=[groups[i] for i in oo[:3]];newtop=[groups[i] for i in no[:3]];fulltop=[groups[i] for i in fo[:3]]
            overlap=len(set(oldtop)&set(newtop));rho=float(spearmanr(oa,na).statistic)
            base={'target':target,'Regime_code':code,'n_common':len(npart),'n_dates_common':npart.Date.nunique(),
                'old_task':'forward_year_CPU_models','new_task':'buffered_month_interpolation_CUDA_models'}
            tops.append({**base,'old_top1':oldtop[0],'new_top1':newtop[0],'top1_same':oldtop[0]==newtop[0],
                'old_top3':'|'.join(oldtop),'new_top3':'|'.join(newtop),
                'old_top1_weather_pct':100*oa[oo[0]]/oa.sum(),'new_top1_weather_pct':100*na[no[0]]/na.sum()})
            similarities.append({**base,'Spearman_21_groups':rho,'top3_overlap_count':overlap,
                'top3_Jaccard':overlap/(6-overlap),'top1_same':oldtop[0]==newtop[0]})
            for i,g in enumerate(groups):values.append({**base,'group':g,'old_mean_abs_SHAP':oa[i],'new_mean_abs_SHAP':na[i],
                'old_mean_signed_SHAP':os[i],'new_mean_signed_SHAP':ns[i],
                'old_weather_pct':100*oa[i]/oa.sum(),'new_weather_pct':100*na[i]/na.sum(),'old_rank':int(orr[i]),'new_rank':int(nrr[i])})
            mix.append({'target':target,'Regime_code':code,'model_task_held_fixed':'same_historical_month_block_OOF_models',
                'n_full_paired':len(fpart),'n_common_2018_2024':len(npart),'n_early_2015_2017':len(fpart)-len(npart),
                'full_paired_top1':fulltop[0],'common_top1':newtop[0],'evaluation_sample_mix_changes_top1':fulltop[0]!=newtop[0],
                'full_top3':'|'.join(fulltop),'common_top3':'|'.join(newtop),
                'Spearman_21_full_vs_common':float(spearmanr(fa,na).statistic),
                'top3_overlap_full_vs_common':len(set(fulltop)&set(newtop)),
                'old_forward_common_top1':oldtop[0],'old_vs_new_common_top1_differs':oldtop[0]!=newtop[0]})
            for i,g in enumerate(groups):mix_values.append({'target':target,'Regime_code':code,'group':g,
                'n_full_paired':len(fpart),'n_common':len(npart),'historical_full_mean_abs_SHAP':fa[i],
                'historical_common_mean_abs_SHAP':na[i],'historical_full_rank':int(frr[i]),'historical_common_rank':int(nrr[i])})
    csv(pd.DataFrame(tops),'class_top1_common82991.csv')
    csv(pd.DataFrame(similarities),'class_rank_similarity_common82991.csv')
    csv(pd.DataFrame(values),'all21_group_values_common82991.csv')
    csv(pd.DataFrame(mix),'historical_evaluation_sample_composition_sensitivity.csv')
    csv(pd.DataFrame(mix_values),'all21_historical_full_vs_common_values.csv')
    save(OUT/'independent_comparison_complete.json',{'status':'passed','same_station_day_common_n':82991,
        'n_physical_regimes_per_target':8,'n_weather_groups':21,'source_records':provenance,
        'evaluation_script_sha256':sha(__file__),'no_training_or_GPU_used':True,
        'interpretation':'Common-key differences describe joint sensitivity to model and validation design; within-fixed-historical-model full-vs-common describes evaluation-sample composition. These are not factorial causal estimates of a single design component.'})
    print(pd.DataFrame(tops)[['target','Regime_code','n_common','old_top1','new_top1','top1_same']].to_string(index=False),flush=True)
    print(pd.DataFrame(mix)[['target','Regime_code','full_paired_top1','common_top1','evaluation_sample_mix_changes_top1']].to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while not all((HIST/'folds'/str(o)/(t+'__weather__shared39')/'complete.json').exists() for o in range(5) for t in TARGETS):time.sleep(20)
    main()
