"""Finite state-background benchmarks on calendar-aligned observed history.

55/56-column models use richer information than pure weather models. They do
not redefine a weather-only result, and no contemporaneous target is an input.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
from validate_changsha_models_extended import metrics, period
import numpy as np
import pandas as pd
import xgboost as xgb

BASE=ROOT/'outputs/changsha_optimization_20261112'
OUT=BASE/'污染背景参照'
KEYS=['source_excel_row','Site','Date']
SEASONS=['春季','夏季','秋季','冬季']
SELECTORS=['global',*SEASONS]
GRID=list(itertools.product([2,4,6],[12,30]))
SEED=20261111


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,(Path,pd.Timestamp)):return str(v)
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v).__name__)


def save(value,path):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=native),encoding='utf-8')
    temporary.replace(path)


def prepare():
    import train_changsha_weather_optimization_v3 as main
    data,base,config,_,reference=main.prepare()
    setting=next(v for v in config.values() if v['target']=='CPM')
    columns=setting['features']
    assert len(columns)==49 and not any(c in columns for c in ['CPM','CO3','CCO','CNO2','CSO2'])
    features=base[columns].copy()
    calendar=pd.date_range(data.Date.min(),data.Date.max())
    histories=[]; audits=[]
    for site,part in data.groupby('Site',sort=True):
        indexed=part.set_index('Date').reindex(calendar)
        previous=indexed[['CPM','CO3']].shift(1)
        local=pd.DataFrame(index=part.index)
        for pollutant in ['CPM','CO3']:
            values={f'state_{pollutant}_lag1':previous[pollutant],
                    f'state_{pollutant}_mean_prev3':previous[pollutant].rolling(3,min_periods=3).mean(),
                    f'state_{pollutant}_mean_prev7':previous[pollutant].rolling(7,min_periods=7).mean()}
            for name,series in values.items():local[name]=series.reindex(part.Date).to_numpy()
        histories.append(local)
        audit=part[KEYS].copy()
        audit['lag1_source_excel_row']=indexed.source_excel_row.shift(1).reindex(part.Date).to_numpy()
        audit['lag1_expected_date']=part.Date-pd.Timedelta(days=1)
        audit['prior3_start']=part.Date-pd.Timedelta(days=3)
        audit['prior7_start']=part.Date-pd.Timedelta(days=7)
        audit['history_end']=part.Date-pd.Timedelta(days=1)
        audit['prior7_records']=indexed.source_excel_row.notna().astype(float).shift(1).rolling(7,min_periods=7).sum().reindex(part.Date).to_numpy()
        audits.append(audit)
    history=pd.concat(histories).sort_index().astype(np.float32)
    features=pd.concat([features,history],axis=1).astype(np.float32)
    assert len(features)==35646 and len(history.columns)==6
    specs={}
    for target in ['CPM','CO3']:
        other='CO3' if target=='CPM' else 'CPM'
        for spec in ['history55','conditional56']:
            mapping={k:list(v) for k,v in setting['groups'].items()}
            mapping['前期PM₂.₅背景']=[c for c in history if '_CPM_' in c]
            mapping['前期O₃背景']=[c for c in history if '_CO3_' in c]
            inputs=[*columns,*history.columns]
            if spec=='conditional56':
                features[other]=data[other].astype(np.float32)
                inputs.append(other);mapping['同日O₃' if target=='CPM' else '同日PM₂.₅']=[other]
            assert target not in inputs and len(inputs)==(55 if spec=='history55' else 56)
            assert sorted(c for g in mapping.values() for c in g)==sorted(inputs)
            specs[f'{target}__{spec}']={'target':target,'spec':spec,'columns':inputs,'groups':mapping}
    return data,features,specs,pd.concat(audits).sort_index(),reference


def parameters(depth,child,threads):
    return {'objective':'reg:squarederror','eval_metric':'rmse','tree_method':'hist','device':'cpu',
            'max_depth':int(depth),'min_child_weight':int(child),'eta':.05,'lambda':5.,'max_bin':256,
            'subsample':.85,'colsample_bytree':.9,'seed':SEED,'nthread':threads}


def dataset(data,features,columns,target,mask,threads):
    return xgb.DMatrix(features.loc[mask,columns],label=data.loc[mask,target],nthread=threads)


def inner_stage(data,features,setting,year,rounds,threads,folder):
    rows=[];curves={}; target=setting['target'];columns=setting['columns']
    for cid,(depth,child) in enumerate(GRID):
        curves[cid]={s:[] for s in SELECTORS}
        for inner_year in [year-2,year-1]:
            start,stop=period(inner_year)
            train=data.Date.lt(start);valid=data.Date.ge(start)&data.Date.lt(stop)
            assert data.loc[train,'Date'].max()<data.loc[valid,'Date'].min()
            dm=dataset(data,features,columns,target,train,threads)
            evals=[]
            for i,s in enumerate(SELECTORS):
                mask=valid if s=='global' else valid & data.get_season.eq(s)
                assert mask.any()
                evals.append((dataset(data,features,columns,target,mask,threads),f'v{i}'))
            record={}
            xgb.train(parameters(depth,child,threads),dm,num_boost_round=rounds,evals=evals,
                      evals_result=record,verbose_eval=False)
            for i,s in enumerate(SELECTORS):
                values=np.asarray(record[f'v{i}']['rmse'],dtype=float)
                assert values.shape==(rounds,) and np.isfinite(values).all()
                curves[cid][s].append(values)
                rows.extend({'candidate':cid,'depth':depth,'child':child,'inner_year':inner_year,
                             'selector':s,'round':r+1,'RMSE':v,'budget':rounds} for r,v in enumerate(values))
    winners={};summary=[]
    for s in SELECTORS:
        options=[]
        for cid in range(6):
            mean=np.mean(curves[cid][s],axis=0); best=int(mean.argmin())
            option={'candidate':cid,'depth':GRID[cid][0],'child':GRID[cid][1],
                    'rounds':best+1,'inner_RMSE':float(mean[best]),'selector':s}
            options.append(option);summary.append(option)
        winners[s]=min(options,key=lambda d:(d['inner_RMSE'],d['candidate'],d['rounds']))
    write_csv(pd.DataFrame(rows),folder/f'完整内层曲线_{rounds}.csv.gz')
    write_csv(pd.DataFrame(summary),folder/f'候选摘要_{rounds}.csv')
    return winners


def baseline(data,target,train,test):
    training=data.loc[train]; lookup=training.groupby(['Site','get_season'])[target].median().to_dict()
    season=training.groupby('get_season')[target].median().to_dict()
    values=np.array([lookup.get((row.Site,row.get_season),season[row.get_season]) for row in data.loc[test].itertuples()])
    return values


def contribution(model,frame,columns,groups,threads):
    dm=xgb.DMatrix(frame[columns],nthread=threads)
    predicted=model.predict(dm).astype(float)
    raw=model.predict(dm,pred_contribs=True,approx_contribs=False).astype(float)
    result={name:raw[:,[columns.index(c) for c in members]].sum(axis=1) for name,members in groups.items()}
    result['SHAP_bias']=raw[:,-1];output=pd.DataFrame(result,index=frame.index)
    error=float(np.max(np.abs(output.sum(axis=1).to_numpy()-predicted)))
    assert error<.005
    return predicted,output,error


def fit_fold(data,features,setting,year,signature,threads,out):
    folder=out/'逐外年'/str(year)/(setting['target']+'__'+setting['spec']);folder.mkdir(parents=True,exist_ok=True)
    checkpoint=folder/'完成校验.json'
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text(encoding='utf-8'));assert old['signature']==signature
        for name,expected in old['artifact_sha256'].items():assert sha(folder/name)==expected
        print('BACKGROUND_REUSED',year,setting['target'],setting['spec'],flush=True);return old
    before=time.perf_counter()
    winners=inner_stage(data,features,setting,year,1000,threads,folder)
    expanded=any(v['rounds']>=950 for v in winners.values())
    if expanded:winners=inner_stage(data,features,setting,year,2000,threads,folder)
    maxround=2000 if expanded else 1000
    start,stop=period(year);train=data.Date.lt(start);test=data.Date.ge(start)&data.Date.lt(stop)
    columns=setting['columns'];target=setting['target']
    models={};model_paths={}
    for choice in winners.values():
        key=(choice['candidate'],choice['rounds'])
        if key not in models:
            model=xgb.train(parameters(choice['depth'],choice['child'],threads),
                            dataset(data,features,columns,target,train,threads),num_boost_round=choice['rounds'])
            name=f'XGB_c{key[0]}_r{key[1]}.ubj';model.save_model(folder/name)
            models[key]=model;model_paths[str(key)]=name
    saved=data.loc[test,[*KEYS,'custom_year','get_season','Regime_code','CPM','CO3']].copy()
    saved['outer_year']=year;saved['target']=target;saved['spec']=setting['spec'];saved['target_value']=data.loc[test,target]
    rawglobal,shapglobal,error=contribution(models[(winners['global']['candidate'],winners['global']['rounds'])],
                                         features.loc[test],columns,setting['groups'],threads)
    saved['pred_global']=rawglobal;saved['pred_season_gate']=np.nan
    shap_gate=pd.DataFrame(index=saved.index,columns=shapglobal.columns,dtype=float);errors=[error]
    routes=[]
    for s in SEASONS:
        mask=test & data.get_season.eq(s);choice=winners[s]
        values,phi,e=contribution(models[(choice['candidate'],choice['rounds'])],features.loc[mask],columns,setting['groups'],threads)
        saved.loc[mask,'pred_season_gate']=values;shap_gate.loc[mask]=phi;errors.append(e)
        routes.append({'outer_year':year,'target':target,'spec':setting['spec'],'season':s,**choice,
                       'model_path':str((folder/model_paths[str((choice['candidate'],choice['rounds']))]).resolve())})
    saved['pred_site_season']=baseline(data,target,train,test)
    lag=features.loc[test,'state_'+target+'_lag1'].to_numpy(float)
    saved['persistence_lag1_available']=np.isfinite(lag)
    saved['pred_persistence']=np.where(np.isfinite(lag),lag,saved.pred_site_season)
    assert len(saved)==int(test.sum()) and np.isfinite(saved.filter(like='pred_').to_numpy()).all()
    write_csv(saved,folder/'OOF预测.csv')
    for label,phi in [('global',shapglobal),('season_gate',shap_gate)]:
        full=pd.concat([saved[[*KEYS,'outer_year','target','spec','target_value','get_season','Regime_code']],phi],axis=1)
        full['pipeline']=label;full['prediction']=saved['pred_'+label]
        assert np.max(np.abs(phi.sum(axis=1)-full.prediction))<.005
        write_csv(full,folder/f'OOF分组SHAP_{label}.csv')
    write_csv(pd.DataFrame(routes),folder/'季节路由.csv')
    info={'signature':signature,'outer_year':year,**setting,'selected':winners,'expanded':expanded,
          'train_first':data.loc[train,'Date'].min(),'train_last':data.loc[train,'Date'].max(),
          'test_first':data.loc[test,'Date'].min(),'test_last':data.loc[test,'Date'].max(),
          'n_train':int(train.sum()),'n_test':int(test.sum()),'models':model_paths,'max_SHAP_sum_error':max(errors),
          'unresolved_budget':any(v['rounds']>=maxround-50 for v in winners.values()),
          'inner_fit_count':12*(2 if expanded else 1),'outer_fit_count':len(models),
          'metrics':{c:metrics(saved.target_value,saved[c]) for c in saved if c.startswith('pred_')},
          'elapsed_seconds':time.perf_counter()-before}
    save(info,folder/'模型与选择.json')
    artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='完成校验.json'}
    seal={**{k:info[k] for k in ['signature','outer_year','target','spec','n_train','n_test','inner_fit_count','outer_fit_count','unresolved_budget']},
          'artifact_sha256':artifacts}
    save(seal,checkpoint)
    print('BACKGROUND_FOLD_COMPLETE',year,target,setting['spec'],
          {k:round(v['RMSE'],3) for k,v in info['metrics'].items()},flush=True)
    return seal


def run(out=OUT,threads=1,protocol_only=False):
    out.mkdir(parents=True,exist_ok=True)
    data,features,specs,audit,reference=prepare()
    import train_changsha_weather_optimization_v3 as main
    rules={'version':'pollution-background-v3-20261112','source_sha256':sha(SOURCE),'script_sha256':sha(__file__),
           'physical_helper_sha256':sha(main.__file__),'seed':SEED,'threads':threads,'years':list(range(2018,2025)),
           'main_weather_protocol_sha256':sha(BASE/'模型训练/运行协议.json'),
           'CNY_table_sha256':sha(BASE/'春节日期_2015至2025_官方核对.csv'),
           'information':{'history55':'49 weather/calendar plus both observed pollutant lag1/previous3mean/previous7mean',
                          'conditional56':'history55 plus contemporary other pollutant, never the target'},
           'rolling_history':'Earlier observed outcomes in a test year may enter later dates; not a year-start annual forecast.',
           'grid':GRID,'initial_rounds':1000,'extension_rounds':2000,
           'extension':'Any global or 4season winner >=950 causes all6 x 2inner complete 2000 curves once.',
           'selection':'Mean two strictly earlier inner-year same-round RMSE, globally and separately for known calendar seasons.',
           'features':specs,'feature_sha256':hashlib.sha256(np.ascontiguousarray(features.to_numpy(np.float32)).tobytes()).hexdigest(),
           'no_outer_selection':True,'not_weather_only':True,'max_folds':28,
           'development_context':'New retrospective revision after reviewing previous annual OOF errors; not a new untouched blind period.',
           'native_predictions_unclipped':True,'warmup_without_fake_OOF':10672}
    signature=hashlib.sha256(json.dumps(rules,ensure_ascii=False,sort_keys=True,default=native).encode()).hexdigest()
    path=out/'运行协议.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))['signature']==signature
    else:save({**rules,'signature':signature},path)
    write_csv(audit,out/'污染背景_真实日历来源审计.csv')
    write_csv(pd.DataFrame([{'feature':c,'missing_source_rows':int(features[c].isna().sum())} for c in features]),out/'特征与缺测.csv')
    descriptors=[{'outer_year':year,'target':s['target'],'spec':s['spec'],
                  'folder':str((out/'逐外年'/str(year)/(s['target']+'__'+s['spec'])).resolve()),
                  'checkpoint':str((out/'逐外年'/str(year)/(s['target']+'__'+s['spec'])/'完成校验.json').resolve())}
                 for year in range(2018,2025) for s in specs.values()]
    save({'signature':signature,'descriptors':descriptors},out/'输出schema与模型描述.json')
    print('BACKGROUND_PROTOCOL_READY',signature,flush=True)
    if protocol_only:return
    started=time.perf_counter();seals=[]
    for year in range(2018,2025):
        for setting in specs.values():seals.append(fit_fold(data,features,setting,year,signature,threads,out))
    tables=[]
    for descriptor in descriptors:
        frame=pd.read_csv(Path(descriptor['folder'])/'OOF预测.csv',parse_dates=['Date']);tables.append(frame)
    combined=pd.concat(tables,ignore_index=True)
    assert len(combined)==24974*4
    for _,part in combined.groupby(['target','spec']):
        pd.testing.assert_frame_equal(part[KEYS].sort_values(KEYS).reset_index(drop=True),
                                      reference[KEYS].sort_values(KEYS).reset_index(drop=True),check_dtype=False)
    write_csv(combined,out/'完整OOF_两目标两规格.csv')
    save({'signature':signature,'folds':len(seals),'source_records':35646,'OOF_per_configuration':24974,
          'inner_fits':sum(s['inner_fit_count'] for s in seals),'outer_fits':sum(s['outer_fit_count'] for s in seals),
          'unresolved_folds':[s for s in seals if s['unresolved_budget']],
          'not_weather_only':True,'elapsed_seconds':time.perf_counter()-started,
          'output_sha256':{'完整OOF_两目标两规格.csv':sha(out/'完整OOF_两目标两规格.csv')}},out/'完成计算元数据.json')
    print('BACKGROUND_ALL_COMPLETE',len(seals),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--protocol-only',action='store_true');parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args();run(args.out,args.threads,args.protocol_only)
