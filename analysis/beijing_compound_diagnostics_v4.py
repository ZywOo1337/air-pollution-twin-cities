"""Descriptive four-state PM/O3 diagnostics for the seven frozen PM routes.

Default: register only (stdlib). --run requires all three independent model
audit groups complete. No fitting, clustering, threshold estimation or CI.
"""
from pathlib import Path
import sys,json,hashlib,argparse,os
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'outputs/beijing_refinement_20261118'
OUT=PARENT/'compound_diagnostics'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
SOURCE_SHA='598bb3d9d97cac4771ebe57829f64eb20289417adac550f0a26c8897da8389a5'
KEYS=['source_row','Date','Site']
ROUTES={'original39_XGB':('transport_models','original39_uniform'),
        'leafwise_XGB':('','leafwise_XGB'),'trend_residual_XGB':('','trend_residual_XGB'),
        'inner_selected':('','inner_selected'),'transport_matched':('transport_models','matched'),
        'transport_nested':('transport_models','nested'),'positive_trend_XGB':('positive_trend_models','positive_trend_XGB')}
STATES=[{'id':0,'code':'neither_high','label':'PM₂.₅与O₃均未超既定研究阈值'},
        {'id':1,'code':'PM_only_high','label':'仅PM₂.₅高值'},
        {'id':2,'code':'O3_only_high','label':'仅O₃高值'},
        {'id':3,'code':'joint_high','label':'PM₂.₅–O₃联合高值'}]
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for value in iter(lambda:stream.read(1024*1024),b''):h.update(value)
    return h.hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.part')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(path)
def normpath(path):return os.path.normcase(os.path.abspath(str(path)))
def register():
    parents={block:read(PARENT/block/'protocol.json') for block in ['', 'transport_models','positive_trend_models']}
    assert all(p['source_sha256']==SOURCE_SHA for p in parents.values())
    p={'version':'beijing-seven-PM-routes-four-state-descriptive-v4-20261118','source_sha256':SOURCE_SHA,
       'source_path':str(SOURCE),'diagnostic_producer_sha256':sha(__file__),
       'parent_protocols':{block:{'signature':v['signature'],'protocol_sha256':sha(PARENT/block/'protocol.json'),
           'producer_sha256':v['producer_sha256']} for block,v in parents.items()},
       'routes':{route:{'block':block,'OOF_route':stored,'path_template':str(PARENT/block/('{task}_'+stored+'_OOF.parquet'))} for route,(block,stored) in ROUTES.items()},
       'cohorts':{'historical':{'code':'paired_PM_O3_115891','n':115891},'forward':{'code':'paired_PM_O3_82991','n':82991}},
       'state_definitions':STATES,'thresholds':{'CPM':75.,'CO3_MDA8':160.,'unit':'ug/m3','comparison':'strictly greater than; equality is not high'},
       'threshold_interpretation':'Fixed prior-study diagnostic thresholds, not a statement of current regulatory standards or thresholds newly inferred from the results.',
       'target':'PM concentration prediction error; observed O3 is used only to label evaluation subgroups, never as a new predictor or refitting variable.',
       'eligibility':'Original CPM and CO3 both observed, with each original station-day kept separately. Main-model eligible cohorts and scores remain unchanged.',
       'tasks':{'historical':'five purged held-month original OOF folds; both earlier/later training permitted',
                'forward':'seven research years2018..2024; original forward OOF folds only'},
       'scopes':['all','season','original_fixed_regime'],'all_four_states_in_each_scope':True,
       'metrics':['n','n_dates','RMSE','MAE','bias','R2','Pearson_r','nonpositive_predictions'],
       'uncertainty':'Descriptive tables only; no confidence intervals, p-values, model refits, SHAP thresholds or new clustering.',
       'range_caution':'State-specific concentrations have different restricted ranges; compare error and sample/date support alongside R2. Pearson r is not sqrt(R2).',
       'run_gate':'All A/B,C,D current independent forward/historical reports passed with SHA-bound inputs and output files; previous scientific workers exited. Manual --run only.',
       'plot_scope':'Any figure from these tables is a descriptive pollution-state diagram, not a meteorological clustering or causal effect result.'}
    p['signature']=hashlib.sha256(json.dumps(p,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    path=OUT/'protocol.json'
    if path.exists():assert read(path)==p
    else:save(path,p)
    return p
def run():
    p=register();assert sha(SOURCE)==SOURCE_SHA
    bindings={str(SOURCE):SOURCE_SHA};reports={}
    for block,expected in p['parent_protocols'].items():
        folder=PARENT/block;complete=read(folder/'evaluation/complete.json')
        assert complete['status']=='passed' and complete['signature']==expected['signature'] and complete['sequential_children_exited']
        assert sha(folder/'protocol.json')==expected['protocol_sha256']
        for task in ['forward','historical']:
            path=folder/'evaluation'/task/'independent_evaluation_complete.json';report=read(path)
            assert sha(path)==complete['task_reports'][task]
            assert report['status']=='passed' and report['task']==task and report['signature']==expected['signature']
            assert report['protocol_sha256']==expected['protocol_sha256'] and report['producer_sha256']==expected['producer_sha256']
            for filename,h in report['outputs_sha256'].items():assert sha(path.parent/filename)==h
            reports[block+'/'+task]=report;bindings[str(path)]=sha(path)
        bindings[str(folder/'evaluation/complete.json')]=sha(folder/'evaluation/complete.json')
    # No scientific package is imported until the completed-audit gates above.
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
    for folder in ['.analysis_libs','.beijing_data_libs']:sys.path.insert(0,str(ROOT/folder))
    import numpy as np
    import pandas as pd
    data=pd.read_parquet(SOURCE,columns=['Date','Site','CPM','CO3','custom_year','get_season']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns');data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and int((data.CPM.notna()&data.CO3.notna()).sum())==115891
    cluster=PARENT.parent/'beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
    labels=pd.read_parquet(cluster,columns=['Date','Site','Regime_code']);labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns');bindings[str(cluster)]=sha(cluster)
    common=data.loc[data.CPM.notna()&data.CO3.notna()].merge(labels,on=['Date','Site'],how='left',validate='one_to_one')
    assert common.Regime_code.notna().all() and common.Regime_code.nunique()==8
    common['state_id']=(common.CPM.to_numpy()>75).astype(np.int8)+2*(common.CO3.to_numpy()>160).astype(np.int8)
    common['state_code']=common.state_id.map({s['id']:s['code'] for s in STATES})
    metrics_rows=[];support=[];keychecks=[];output_paths=[]
    def metric(y,pred):
        y=np.asarray(y,dtype=float);pred=np.asarray(pred,dtype=float)
        if len(y)==0:return {'n':0,'RMSE':None,'MAE':None,'bias':None,'R2':None,'Pearson_r':None,'nonpositive_predictions':0,'status':'no_observations'}
        assert np.isfinite(y).all() and np.isfinite(pred).all();err=pred-y;yc=y-y.mean();pc=pred-pred.mean();sums=float(yc@yc);den=float(np.sqrt(sums*(pc@pc)))
        return {'n':len(y),'RMSE':float(np.sqrt(np.mean(err**2))),'MAE':float(np.mean(abs(err))),'bias':float(err.mean()),
            'R2':float(1-(err@err)/sums) if sums>0 else None,'Pearson_r':float((yc@pc)/den) if den>0 else None,
            'nonpositive_predictions':int((pred<=0).sum()),'status':'descriptive_only'}
    def scopes(frame):
        yield 'all','all',frame
        for scope,column in [('season','get_season'),('regime','Regime_code')]:
            for name,part in frame.groupby(column,observed=True,sort=True):yield scope,str(name),part
    for task in ['historical','forward']:
        paired=common.copy() if task=='historical' else common.loc[common.custom_year.between(2018,2024)].copy()
        paired=paired.sort_values('source_row').reset_index(drop=True);expected=p['cohorts'][task]['n'];cohort=p['cohorts'][task]['code']
        assert len(paired)==expected
        for route,(block,stored) in ROUTES.items():
            path=PARENT/block/(task+'_'+stored+'_OOF.parquet');report=reports[block+'/'+task]
            audited={normpath(k):v for k,v in report['predictor_inputs_and_prediction_bindings'].items()}
            assert normpath(path) in audited and sha(path)==audited[normpath(path)]
            f=pd.read_parquet(path,columns=KEYS+['CPM','prediction']);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
            assert len(f)==(118344 if task=='historical' else 84367) and not f.duplicated(KEYS).any()
            truth=data.loc[data.CPM.notna()&(data.custom_year.between(2018,2024) if task=='forward' else True),KEYS+['CPM']]
            pd.testing.assert_frame_equal(truth.reset_index(drop=True),f.sort_values('source_row').reset_index(drop=True)[KEYS+['CPM']],check_exact=True)
            f=paired[KEYS+['CPM']].merge(f.rename(columns={'CPM':'audited_truth'}),on=KEYS,how='left',validate='one_to_one')
            np.testing.assert_array_equal(f.CPM,f.audited_truth);assert len(f)==expected and np.isfinite(f.prediction).all()
            paired['prediction_'+route]=f.prediction.to_numpy();bindings[str(path)]=sha(path)
            keychecks.append({'task':task,'route':route,'cohort':cohort,'n':expected,'n_dates':int(paired.Date.nunique()),'same_original_truth_and_keys':True,'all_predictions_in_independent_audit_bindings':True})
        path=OUT/(task+'_paired_four_state_predictions.parquet');paired.to_parquet(path,index=False);output_paths.append(path)
        for scope,group,part in scopes(paired):
            for state in STATES:
                z=part.loc[part.state_id.eq(state['id'])]
                context={'task':task,'cohort':cohort,'scope':scope,'group':group,'state_id':state['id'],'state_code':state['code'],'state_label':state['label'],
                    'n_dates':int(z.Date.nunique()),'n_sites':int(z.Site.nunique())}
                support.append({**context,'n':len(z),'fraction_of_scope':float(len(z)/len(part)) if len(part) else None,
                    'mean_PM':float(z.CPM.mean()) if len(z) else None,'mean_O3_MDA8':float(z.CO3.mean()) if len(z) else None,
                    'min_date':z.Date.min().strftime('%Y-%m-%d') if len(z) else None,'max_date':z.Date.max().strftime('%Y-%m-%d') if len(z) else None})
                for route in ROUTES:metrics_rows.append({**context,'route':route,**metric(z.CPM,z['prediction_'+route])})
        counts=paired.groupby('state_id').size();assert int(counts.sum())==expected
    for name,records in [('compound_state_metrics.csv',metrics_rows),('compound_state_support.csv',support),('same_key_route_audit.csv',keychecks)]:
        path=OUT/name;pd.DataFrame(records).to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g');output_paths.append(path)
    text=('固定研究阈值：PM₂.₅>75 μg/m³、O₃（MDA8）>160 μg/m³；等于阈值归入未超阈。这是前期研究既定的描述性分组，不表述为现行国标。\n'
          '历史任务仅在原115891条PM₂.₅与O₃共同观测有效记录比较，逐年向前任务对应82991条共同记录；所有7路线在每个组内使用完全相同的日期、站点与PM₂.₅真实值。原模型主评分样本和全部观测均未删改。\n'
          '四态分别为均未超阈、仅PM₂.₅高值、仅O₃高值、联合高值。它们是观测污染状态，不是新的气象聚类；O₃仅用于留出预测的分组诊断，未据此增加模型输入或重新训练。\n'
          '表格仅描述真实留出PM₂.₅预测的RMSE、MAE、偏差、R²、Pearson r与站点日/日期支持量；不计算推断置信区间或P值，不估计新的机制或阈值Bootstrap。R²使用1−SSE/SST，不能用r²替代；各污染状态浓度范围不同，需结合误差、偏差和日期数解读。\n')
    path=OUT/'四种污染状态_口径说明.txt';path.write_text(text,encoding='utf-8');output_paths.append(path)
    report={'status':'complete_descriptive_only','signature':p['signature'],'protocol_sha256':sha(OUT/'protocol.json'),'producer_sha256':sha(__file__),
        'source_sha256':SOURCE_SHA,'input_and_independent_report_bindings':bindings,'source_observations_or_models_modified':False,
        'models_fit':0,'new_clustering':False,'new_threshold_estimation_or_CI':False,'route_count':7,'states':4,
        'historical_common_n':115891,'forward_common_n':82991,'metric_rows':len(metrics_rows),'support_rows':len(support),
        'outputs_sha256':{v.name:sha(v) for v in output_paths}}
    save(OUT/'complete.json',report);print('COMPOUND_DIAGNOSTICS_COMPLETE_DESCRIPTIVE_ONLY',115891,82991,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:run()
    else:p=register();print('COMPOUND_DIAGNOSTICS_REGISTERED_NO_SCIENCE_NO_FIT',p['signature'],flush=True)
