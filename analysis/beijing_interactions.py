"""Exact RH by same-day O3 interactions on every genuine Beijing OOF row."""
from pathlib import Path
import sys,json,time
ROOT=Path(__file__).resolve().parents[1]
for folder in ['analysis','.analysis_libs','.beijing_data_libs']:
    sys.path.insert(0,str(ROOT/folder))
import numpy as np
import pandas as pd
import beijing_model_training as model
from beijing_explanations import gpu_lock,csv
from beijing_exact_pair_shap import exact_pair_shap,validate_device_against_cpu
OUT=ROOT/'outputs/beijing_analysis_20261116/interactions'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,x,settings=model.prepare();setting=settings[2]
    pieces=[];checks=[]
    for year in model.YEARS:
        folder=model.OUT/'outer'/str(year)/model.config_key(setting)
        dest=OUT/str(year);dest.mkdir(exist_ok=True)
        seal=dest/'complete.json'
        if seal.exists():
            info=json.loads(seal.read_text(encoding='utf-8'))
            assert model.sha(dest/'exact_pair.parquet')==info['sha256']
            assert model.sha(folder/'selection.json')==info['selection_sha256']
        else:
            oof=pd.read_parquet(folder/'OOF_predictions.parquet')
            keys=oof.model_xgb_global.unique();assert len(keys)==1
            descriptor,b,linear=model.load_outer_model(folder,keys[0]);assert linear is None
            sub=x.iloc[oof.source_row][descriptor['tree_features']]
            with gpu_lock():
                check=validate_device_against_cpu(b,sub.iloc[np.linspace(0,len(sub)-1,48,dtype=int)],
                    'Day_RH','CO3',device='cuda:0',tolerance=.0002,n_jobs=2)
                assert check['passed'],check
                result=exact_pair_shap(b,sub,'Day_RH','CO3',device='cuda:0',
                    n_jobs=2,batch_rows=1024,backend='native')
            assert result['metadata']['max_native_additivity_error']<.005
            f=oof[['source_row','Date','Site','custom_year','get_season','CPM','CO3','pred_xgb_global']].copy()
            f['Day_RH']=sub.Day_RH.to_numpy()
            for name in ['pair_2phi','main_i','main_j','ordinary_i','ordinary_j']:
                f[name]=result[name]
            raw=pd.read_parquet(ROOT/'outputs/beijing_analysis_20261116/explanations/folds'/str(year)/
                model.config_key(setting)/'xgb_global/feature_shap.parquet')
            err=float(np.max(np.abs(raw[['SHAP__Day_RH','SHAP__CO3']].to_numpy()-f[['ordinary_i','ordinary_j']].to_numpy())))
            assert err<.003,err
            f.to_parquet(dest/'exact_pair.parquet',index=False)
            info={'year':year,'n':len(f),'sha256':model.sha(dest/'exact_pair.parquet'),
                'selection_sha256':model.sha(folder/'selection.json'),'validation':check,
                'ordinary_error':err,'metadata':result['metadata']}
            model.save_json(seal,info)
            print('INTERACTION_DONE',year,len(f),flush=True)
        pieces.append(pd.read_parquet(dest/'exact_pair.parquet'));checks.append(info)
    f=pd.concat(pieces,ignore_index=True).sort_values('source_row')
    assert len(f)==82991 and f.source_row.is_unique
    f.to_parquet(OUT/'北京全部OOF_RH与臭氧精确交互.parquet',index=False)
    # Quantile boundaries calculated once on the full OOF reference; every cell
    # retains true physical bounds, counts and unique dates for honest rendering.
    edges={v:np.unique(np.quantile(f[v],np.linspace(0,1,11))) for v in ['Day_RH','CO3']}
    for v in edges:f['bin_'+v]=pd.cut(f[v],edges[v],include_lowest=True,labels=False)
    rows=[]
    for season,part in [('全部',f),*list(f.groupby('get_season'))]:
        for i in range(len(edges['Day_RH'])-1):
            for j in range(len(edges['CO3'])-1):
                z=part.loc[(part.bin_Day_RH==i)&(part.bin_CO3==j)]
                rows.append({'season':season,'rh_bin':i+1,'o3_bin':j+1,
                    'rh_low':edges['Day_RH'][i],'rh_high':edges['Day_RH'][i+1],
                    'o3_low':edges['CO3'][j],'o3_high':edges['CO3'][j+1],
                    'n':len(z),'n_dates':z.Date.nunique(),
                    'supported':len(z)>=30 and z.Date.nunique()>=10,
                    'pair_2phi_mean':z.pair_2phi.mean(),'pair_2phi_median':z.pair_2phi.median(),
                    'PM_observed_mean':z.CPM.mean(),'PM_predicted_mean':z.pred_xgb_global.mean()})
    csv(pd.DataFrame(rows),OUT/'全OOF交互热力图_物理边界与样本支持.csv')
    # Daily means permit cases to connect to exactly the same OOF explanation.
    csv(f.groupby('Date',as_index=False).agg(n=('source_row','size'),pair_2phi=('pair_2phi','mean'),
        RH_main=('main_i','mean'),O3_main=('main_j','mean')),
        OUT/'逐日真实OOF交互与主效应.csv')
    model.save_json(OUT/'complete.json',{'status':'complete','n_all_OOF':len(f),'dates':f.Date.nunique(),
        'method':'official exact native XGBoost interactions on outer-held-out rows',
        'pair_convention':'2Phi_ij = Phi_ij + Phi_ji, signed units ug/m3',
        'all_rows_explained':True,'minimum_cell_support':{'records':30,'dates':10},'folds':checks})

if __name__=='__main__':main()
