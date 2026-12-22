"""Supplementary matched-information linear baseline; no changes to tree protocols."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(key,'1')
import hashlib
import json
from pathlib import Path
from time import perf_counter
from model_changsha_pm25_ozone import ROOT,SOURCE,write_csv,SEASONS
import train_changsha_weather_optimization_v3 as main
from validate_changsha_models_extended import period,metrics
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE=ROOT/'outputs/changsha_optimization_20261112'
OUT=BASE/'同输入Ridge49'
KEYS=['source_excel_row','Site','Date']
ALPHAS=[.1,1.,10.,100.,1000.]
SELECTORS=['global',*SEASONS]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(value,path):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')


def estimator(alpha):return Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
    ('scale',StandardScaler()),('ridge',Ridge(alpha=alpha,fit_intercept=True,solver='svd'))])


def run():
    started=perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'Ridge49计算元数据.json').exists():raise ValueError('Completed baseline exists; do not replace.')
    data,x,settings,_,reference=main.prepare()
    assert x.shape==(35646,49)
    protocol={'source_sha256':sha(SOURCE),'script_sha256':sha(__file__),'main_helper_sha256':sha(main.__file__),
        'main_protocol_sha256':sha(BASE/'模型训练/运行协议.json'),'CNY_table_sha256':sha(BASE/'春节日期_2015至2025_官方核对.csv'),
        'features':list(x),'feature_sha256':hashlib.sha256(np.ascontiguousarray(x.to_numpy(np.float32)).tobytes()).hexdigest(),
        'alphas':ALPHAS,'targets':['CPM','CO3'],'outer_years':list(range(2018,2025)),
        'inner':'Two earlier research years; all preprocessing fitted only on each fit training data.',
        'selectors':'Mean two inner raw-scale RMSE globally and within each known calendar season.',
        'model':'Median imputer + StandardScaler + Ridge(SVD), same49 predictors as new trees.',
        'development_context':'Supplementary comparator frozen after early tree/background folds, before this new baseline fit; does not alter tree selection.',
        'raw_predictions_unclipped':True}
    path=OUT/'补充线性参照协议.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==protocol
    else:save(protocol,path)
    all_predictions=[];all_choices=[];inner_count=outer_count=0;checkpoints=[]
    for target in ['CPM','CO3']:
        for year in range(2018,2025):
            folder=OUT/str(year)/target;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'完成校验.json').exists():raise ValueError('Unexpected partial rerun; review checkpoint rather than overwrite.')
            rows=[]
            for alpha in ALPHAS:
                for inner in [year-2,year-1]:
                    start,stop=period(inner);train=data.Date.lt(start);valid=data.Date.ge(start)&data.Date.lt(stop)
                    fitted=estimator(alpha).fit(x.loc[train],data.loc[train,target]);inner_count+=1
                    pred=pd.Series(fitted.predict(x.loc[valid]),index=data.index[valid])
                    for selector in SELECTORS:
                        take=valid if selector=='global' else valid&data.get_season.eq(selector)
                        rows.append({'target':target,'outer_year':year,'inner_year':inner,'alpha':alpha,
                                     'selector':selector,**metrics(data.loc[take,target],pred.loc[take])})
            scores=pd.DataFrame(rows)
            choices=scores.groupby(['selector','alpha'],as_index=False).RMSE.mean().sort_values(['selector','RMSE','alpha'],kind='stable').groupby('selector',sort=False).head(1)
            selected=choices.set_index('selector').alpha.to_dict();assert set(selected)==set(SELECTORS)
            start,stop=period(year);train=data.Date.lt(start);test=data.Date.ge(start)&data.Date.lt(stop)
            fitted={a:estimator(a).fit(x.loc[train],data.loc[train,target]) for a in sorted(set(selected.values()))};outer_count+=len(fitted)
            output=data.loc[test,[*KEYS,'custom_year','get_season','Regime_code','CPM','CO3']].copy()
            output['target']=target;output['outer_year']=year;output['target_value']=data.loc[test,target]
            output['pred_ridge49_global']=fitted[selected['global']].predict(x.loc[test])
            output['pred_ridge49_season_gate']=np.nan
            for season in SEASONS:
                take=test&data.get_season.eq(season)
                output.loc[take,'pred_ridge49_season_gate']=fitted[selected[season]].predict(x.loc[take])
            for alpha,model in fitted.items():joblib.dump(model,folder/f'Ridge_alpha{alpha:g}.joblib')
            write_csv(scores,folder/'两内年全部候选.csv');write_csv(choices,folder/'选择与路线.csv');write_csv(output,folder/'OOF预测.csv')
            stats={c:metrics(output.target_value,output[c]) for c in output if c.startswith('pred_')}
            checkpoint={'target':target,'outer_year':year,'train_last':str(data.loc[train,'Date'].max()),'test_first':str(data.loc[test,'Date'].min()),
                'n_train':int(train.sum()),'n_test':int(test.sum()),'selection':selected,'metrics':stats,
                'artifact_sha256':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}}
            save(checkpoint,folder/'完成校验.json');checkpoints.append(checkpoint)
            all_predictions.append(output);all_choices.append(choices.assign(target=target,outer_year=year))
            print('RIDGE49_FOLD',target,year,{k:round(v['RMSE'],3) for k,v in stats.items()},flush=True)
    combined=pd.concat(all_predictions,ignore_index=True)
    assert len(combined)==24974*2
    for _,part in combined.groupby('target'):
        pd.testing.assert_frame_equal(part[KEYS].sort_values(KEYS).reset_index(drop=True),reference[KEYS].sort_values(KEYS).reset_index(drop=True),check_dtype=False)
    write_csv(combined,OUT/'Ridge49完整OOF预测.csv');write_csv(pd.concat(all_choices,ignore_index=True),OUT/'Ridge49全部选择路线.csv')
    save({'status':'complete','source_rows':35646,'OOF_keys_each_target':24974,'inner_fits':inner_count,'outer_fits':outer_count,
          'protocol_sha256':sha(path),'elapsed_seconds':perf_counter()-started,
          'output_sha256':{n:sha(OUT/n) for n in ['Ridge49完整OOF预测.csv','Ridge49全部选择路线.csv']}},OUT/'Ridge49计算元数据.json')
    print('RIDGE49_COMPLETE',inner_count,outer_count,flush=True)


if __name__=='__main__':run()
