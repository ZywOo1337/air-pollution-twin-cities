"""Fixed-label conditional main-effect roots of the NEW full-data model.

No model fitting or reclustering. Default freezes the postprocessing design and
the exact source/label keys; --run requires the new100-model bootstrap audit.
"""
from pathlib import Path
import sys,json,hashlib,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_model_training as source
from shap_zero_crossing import zero_crossing_diagnostics
import numpy as np
import pandas as pd

PARENT=ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap'
OUT=PARENT/'regime_thresholds'
LABELS=ROOT/'outputs/beijing_analysis_20261116/clustering/北京全部站点_Kmeans聚类结果.parquet'
ORDER=['SPR-C1','SPR-C2','SUM-C1','SUM-C2','AUT-C1','AUT-C2','WIN-C1','WIN-C2']
FEATURES=['Day_RH','CO3'];BINS=[20,15,25]
MIN_RECORDS=30;MIN_DATES=10;REPEATS=100

def sha(path):return source.sha(path)
def arrsha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,default=source.native).encode()).hexdigest()
def save(path,value):source.save_json(path,value)
def csv(frame,path):frame.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.12g',date_format='%Y-%m-%d')

def source_reference():
    data,_,_=source.prepare()
    labels=pd.read_parquet(LABELS)
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    labels=labels.sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    assert len(labels)==127225 and not labels.duplicated(['Date','Site']).any()
    pd.testing.assert_frame_equal(data[['Date','Site']],labels[['Date','Site']],check_exact=True)
    assert labels.source_station_day_id.is_unique
    np.testing.assert_array_equal(labels.source_station_day_id.to_numpy(),data.source_row.to_numpy()+1)
    for field in ['get_season','custom_year']:
        np.testing.assert_array_equal(labels[field].to_numpy(),data[field].to_numpy())
    assert set(labels.Regime_code)==set(ORDER) and labels.Regime_code.notna().all()
    assert labels.groupby('Regime_code').Regime_description.nunique().eq(1).all()
    assert labels.groupby('Regime_code').get_season.nunique().eq(1).all()
    reference=data[['source_row','Date','Site','custom_year','get_season','CPM','CO3','Day_RH']].copy()
    reference['source_station_day_id']=labels.source_station_day_id.to_numpy()
    reference['Regime_code']=labels.Regime_code.to_numpy()
    reference['Regime_description']=labels.Regime_description.to_numpy()
    reference=reference.loc[reference.CPM.notna()&reference.CO3.notna()].reset_index(drop=True)
    assert len(reference)==115891 and reference.source_row.is_unique
    counts=[]
    for order,code in enumerate(ORDER,1):
        part=reference.loc[reference.Regime_code==code]
        full=labels.loc[labels.Regime_code==code]
        assert len(part)>0
        counts.append({'regime_order':order,'Regime_code':code,'get_season':part.get_season.iloc[0],
            'Regime_description':part.Regime_description.iloc[0],'n_full_cluster_rows':len(full),
            'n_reference':len(part),'n_dates':part.Date.nunique(),'n_station_versions':part.Site.nunique(),
            'first_date':part.Date.min(),'last_date':part.Date.max(),
            'RH_min':part.Day_RH.min(),'RH_median':part.Day_RH.median(),'RH_max':part.Day_RH.max(),
            'O3_min':part.CO3.min(),'O3_median':part.CO3.median(),'O3_max':part.CO3.max(),
            'source_rows_sha256':arrsha(part.source_row.to_numpy(dtype=np.int64))})
    counts=pd.DataFrame(counts)
    assert counts.n_reference.sum()==115891 and counts.n_full_cluster_rows.sum()==127225
    return reference,counts

def corner_case_checks():
    # Algorithm checks use constructed numeric curves only; they are not
    # fitted-model results and never enter the scientific output tables.
    import beijing_regime_thresholds_audit_v3 as independent
    x=np.repeat(np.arange(20,dtype=float),40)
    frame=pd.DataFrame({'Date':np.tile(pd.date_range('2020-01-01',periods=40),20)})
    cases={'no_crossing':np.ones(20),'one_root_80_matches':np.arange(20,dtype=float)-9.5,
        'multiple_roots':np.sin(np.arange(20,dtype=float)+.3),
        'sign_changing_zero_plateau':np.r_[np.full(8,-1.),np.zeros(3),np.ones(9)]}
    records=[]
    for name,y in cases.items():
        draws=np.tile(np.repeat(y,40),(100,1))
        if name=='one_root_80_matches':draws[80:]=1
        knots,roots,matches,diagnostics=zero_crossing_diagnostics(x,frame,x,np.repeat(y,40),draws,n_bins=20)
        candidates=independent.expected_candidates(independent.find_roots(knots.x_median.to_numpy(),knots.baseline_median.to_numpy()))
        draw_curves=np.stack([np.median(draws[:,x==value],axis=1) for value in knots.x_median],axis=1)
        expected,ed=independent.expected_matches(knots.x_median.to_numpy(),draw_curves,candidates)
        assert len(candidates)==len(roots)
        np.testing.assert_array_equal(matches.reason.to_numpy(),expected.reason.to_numpy())
        np.testing.assert_allclose(matches.matched_value.to_numpy(dtype=float),expected.matched_value.to_numpy(dtype=float),equal_nan=True)
        pd.testing.assert_frame_equal(diagnostics,ed,check_exact=True)
        if name=='no_crossing':assert roots.empty and matches.empty
        if name=='one_root_80_matches':assert len(roots)==1 and roots.iloc[0].matched==80 and roots.iloc[0].reportable
        if name=='multiple_roots':assert len(roots)>1 and roots.reportable.all()
        if name=='sign_changing_zero_plateau':assert len(roots)==1 and roots.iloc[0].root_kind=='zero_plateau' and not roots.iloc[0].reportable
        records.append({'constructed_curve_case':name,'status':'passed','candidate_count':len(roots)})
    return records

def register():
    OUT.mkdir(parents=True,exist_ok=True)
    reference,counts=source_reference()
    files=[Path(__file__),ROOT/'analysis/beijing_regime_thresholds_audit_v3.py',
        ROOT/'analysis/beijing_regime_thresholds_v3.m',ROOT/'analysis/shap_zero_crossing.py',Path(source.__file__)]
    body={'version':'beijing-fixed-regime-main-effect-roots-v3-20261117',
        'registration_state':'Written during the revised historical experiment, before reading new per-regime bootstrap effects or roots; no old100 effects are accepted.',
        'producer_sha256':sha(__file__),'source_sha256':sha(source.SOURCE),'labels_path':str(LABELS),'labels_sha256':sha(LABELS),
        'parent_path':str(PARENT),'parent_adapter_registration_sha256':sha(PARENT/'adapter_registration.json'),
        'reference_rows':115891,'reference_source_rows_sha256':arrsha(reference.source_row.to_numpy(dtype=np.int64)),
        'fixed_regime_labels_sha256':arrsha(reference.Regime_code.to_numpy(dtype='U6')),
        'regime_order':ORDER,'regime_counts':counts[['Regime_code','n_reference','n_dates','source_rows_sha256']].to_dict('records'),
        'features':FEATURES,'bins':BINS,'minimum_bin_records':MIN_RECORDS,'minimum_bin_dates':MIN_DATES,'repeats':REPEATS,
        'scope':'Conditional main-effect curves and roots of the SAME global PM+O3 full-data model within the eight existing Kmeans regimes; not eight separate models.',
        'effects':'Use only new bootstrap_exact_shap baseline_main and bootstrap_main; exact native interaction diagonals in original concentration units; no class recentering.',
        'binning':'Within each fixed regime, reference-feature quantiles define fixed right-closed bins with open tails; duplicates removed. All100 models use the same reference rows and bins.',
        'matching':'20-bin baseline roots define non-overlapping fixed windows. A point root needs a unique same-direction crossing in that window in >=80/100 refits; all failures remain in100 denominator.',
        'sensitivity':'15/25-bin roots are matched to the same regime-specific20-bin anchors; retain raw resolution baseline roots and an explicit complete status ledger, including absent anchors and zero plateaus.',
        'uncertainty':'Percentile2.5/97.5 of matched roots, conditional on fixed Kmeans labels and fixed hyperparameters. Does not quantify reclustering/selection uncertainty. Curve intervals are pointwise, not simultaneous bands.',
        'interpretation':'A root changes the contribution direction relative to the full-model SHAP background. It is not a chemical or regulatory threshold, and class-wise differences are not separate fitted mechanisms.',
        'display':'Primary RH forest shows every20-bin point candidate, filled with CI only when>=80/100 matched; unstable points hollow. A class with no point root has an explicit empty marker/status and no invented x coordinate. O3 multiple roots retained in a supplement/table.',
        'training_or_reclustering':False,'execution':'Default registers and aligns keys only. --run requires the completed audited new historical bootstrap; no additional models are fitted.',
        'dependencies_sha256':{str(p):sha(p) for p in files}}
    body['signature']=digest(body);path=OUT/'registration.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Frozen regime postprocessing changed'
    else:save(path,body)
    p=OUT/'fixed_regime_reference.parquet'
    if p.exists():pd.testing.assert_frame_equal(pd.read_parquet(p),reference,check_exact=True)
    else:reference.to_parquet(p,index=False)
    csv(counts,OUT/'regime_reference_support.csv')
    save(OUT/'static_QA.json',{'status':'passed','registration_signature':body['signature'],
        'all_source_rows':127225,'paired_reference_rows':len(reference),'n_regimes':8,'sum_group_n':int(counts.n_reference.sum()),
        'Date_Site_exact_alignment':True,'source_station_day_id_equals_source_row_plus1':True,
        'all_regime_labels_fixed':True,'constructed_curve_algorithm_checks':corner_case_checks(),
        'new_or_old_bootstrap_effects_read':False,'model_fits':0,'reclustering_runs':0})
    return reference,counts,body

def load_new_bootstrap(reference,registration):
    protocol=json.loads((PARENT/'protocol.json').read_text(encoding='utf-8'))
    complete=json.loads((PARENT/'bootstrap_complete.json').read_text(encoding='utf-8'))
    audit=json.loads((PARENT/'bootstrap_audit.json').read_text(encoding='utf-8'))
    adapter=json.loads((PARENT/'selection_adapter_audit.json').read_text(encoding='utf-8'))
    assert audit['status']=='passed' and adapter['status']=='passed'
    assert complete['signature']==audit['signature']==protocol['signature']
    assert complete['repeats']==audit['actual_refits']==100
    assert protocol['source_sha256']==registration['source_sha256'] and protocol['reference_rows']==115891
    assert protocol['choice']['policy']=='uniform' and len(protocol['features'])==110
    origin=json.loads(Path(protocol['origin_selection_path']).read_text(encoding='utf-8'))
    assert sha(protocol['origin_selection_path'])==protocol['origin_selection_sha256']
    assert origin['task']=='buffered_month_interpolation' and origin['target']=='CPM'
    assert origin['spec']=='conditional_O3' and origin['information_set']=='shared39'
    assert origin['choice']==protocol['choice']
    fixed=pd.read_parquet(PARENT/'fixed_reference_rows.parquet')
    pd.testing.assert_frame_equal(reference[fixed.columns],fixed,check_exact=True)
    path=PARENT/'bootstrap_exact_shap.npz'
    assert sha(path)==complete['effects_sha256']
    with np.load(path) as arrays:
        np.testing.assert_array_equal(arrays['source_rows'],reference.source_row.to_numpy(dtype=np.int64))
        np.testing.assert_array_equal(arrays['feature_names'],np.asarray(FEATURES))
        baseline=arrays['baseline_main'].copy();bootstrap=arrays['bootstrap_main'].copy()
    assert baseline.shape==(115891,2) and bootstrap.shape==(100,115891,2)
    assert np.isfinite(baseline).all() and np.isfinite(bootstrap).all()
    body={'registration_signature':registration['signature'],'parent_signature':protocol['signature'],
        'parent_protocol_sha256':sha(PARENT/'protocol.json'),'parent_bootstrap_audit_sha256':sha(PARENT/'bootstrap_audit.json'),
        'parent_adapter_audit_sha256':sha(PARENT/'selection_adapter_audit.json'),
        'new_bootstrap_arrays_sha256':sha(path),'baseline_main_values_sha256':arrsha(baseline),
        'bootstrap_main_values_sha256':arrsha(bootstrap),'fixed_regime_reference_sha256':sha(OUT/'fixed_regime_reference.parquet'),
        'choice':protocol['choice'],'same_global_model':True,'fixed_labels':True,'new_model_fits':0}
    body['signature']=digest(body);p=OUT/'resolved_input_protocol.json'
    if p.exists():assert json.loads(p.read_text(encoding='utf-8'))==body,'New bootstrap inputs changed'
    else:save(p,body)
    return baseline,bootstrap,body

def in_window(root,anchor):
    return root['zero_right']>=anchor['window_left'] and (root['zero_left']<anchor['window_right'] or
        (bool(anchor['window_right_closed']) and root['zero_left']==anchor['window_right']))

def annotate(table,info):
    table=table.copy()
    for key,value in reversed(list(info.items())):table.insert(0,key,value)
    return table

def sensitivity_rows(anchors,raw,linked,bins,info):
    rows=[]
    if anchors.empty:
        return [{**info,'anchor_id_20':np.nan,'anchor_kind':'none','direction':'none','anchor_threshold':np.nan,
            'window_left':np.nan,'window_right':np.nan,'status':'no_20_bin_baseline_anchor','candidate_id':np.nan,
            'threshold':np.nan,'matched':0,'total':100,'match_fraction':np.nan,'lo95':np.nan,'hi95':np.nan,'reportable':False}]
    for anchor in anchors.to_dict('records'):
        entry={**info,'anchor_id_20':anchor['candidate_id'],'anchor_kind':anchor['root_kind'],
            'direction':anchor['direction'],'anchor_threshold':anchor['threshold'],
            'window_left':anchor['window_left'],'window_right':anchor['window_right'],
            'candidate_id':np.nan,'threshold':np.nan,'matched':0,'total':100,'match_fraction':0.,
            'lo95':np.nan,'hi95':np.nan,'reportable':False}
        inside=[r for r in raw.to_dict('records') if in_window(r,anchor)]
        if anchor['root_kind']=='zero_plateau':entry['status']='baseline20_zero_plateau_no_point_threshold'
        elif not inside:entry['status']='no_resolution_root_in_20_anchor'
        elif len(inside)>1:entry['status']='multiple_resolution_roots_in_20_anchor'
        elif inside[0]['root_kind']=='zero_plateau':entry['status']='resolution_zero_plateau_in_20_anchor'
        elif inside[0]['direction']!=anchor['direction']:entry['status']='resolution_direction_mismatch_in_20_anchor'
        else:
            part=linked.loc[linked.candidate_id.eq(anchor['candidate_id'])] if bins==20 else linked.loc[linked.anchor_id_20.eq(anchor['candidate_id'])]
            assert len(part)==1
            root=part.iloc[0]
            entry.update({key:root[key] for key in ['candidate_id','threshold','matched','total','match_fraction','lo95','hi95','reportable']})
            entry['status']='stable_root' if root.reportable else 'unstable_root'
        rows.append(entry)
    return rows

def combination_status(curves,raw,roots,bins,anchors):
    supported=curves.supported.to_numpy(dtype=bool)
    has_segment=bool(np.any(supported[:-1]&supported[1:]))
    points=roots.loc[roots.root_kind.ne('zero_plateau')]
    stable=int(points.reportable.sum());raw_point=int(raw.root_kind.ne('zero_plateau').sum())
    if not has_segment:status='no_supported_segment'
    elif raw.empty:status='no_baseline_zero_crossing'
    elif raw_point==0:status='baseline_zero_plateau_only'
    elif bins!=20 and anchors.empty:status='no_20_bin_baseline_anchor'
    elif points.empty:status='no_unique_same_direction_point_in_20_anchor'
    elif stable==0:status='no_stable_root'
    elif stable==1:status='one_stable_root'
    else:status='multiple_stable_roots'
    return {'status':status,'effective_bins':len(curves),'supported_bins':int(supported.sum()),
        'raw_baseline_roots':len(raw),'raw_baseline_point_roots':raw_point,
        'anchored_candidate_roots':len(roots),'anchored_point_roots':len(points),'stable_point_roots':stable}

def forest_rows(roots,statuses,counts):
    rows=[]
    for feature in FEATURES:
        for code in ORDER:
            count=counts.loc[counts.Regime_code==code].iloc[0]
            info={'feature':feature,'regime_order':int(count.regime_order),'Regime_code':code,
                'get_season':count.get_season,'Regime_description':count.Regime_description,
                'n_reference':int(count.n_reference),'n_dates':int(count.n_dates)}
            part=roots.loc[(roots.Regime_code==code)&(roots.feature==feature)&roots.n_bins_requested.eq(20)&roots.root_kind.ne('zero_plateau')]
            status=statuses.loc[(statuses.Regime_code==code)&(statuses.feature==feature)&statuses.n_bins_requested.eq(20)].iloc[0].status
            if part.empty:
                rows.append({**info,'root_order':0,'candidate_id':np.nan,'threshold':np.nan,'lo95':np.nan,'hi95':np.nan,
                    'matched':0,'total':100,'match_fraction':np.nan,'reportable':False,'point_root_present':False,
                    'direction':'none','status':status,'display_CI':False})
            else:
                for order,root in enumerate(part.itertuples(index=False),1):
                    rows.append({**info,'root_order':order,'candidate_id':root.candidate_id,'threshold':root.threshold,
                        'lo95':root.lo95,'hi95':root.hi95,'matched':root.matched,'total':100,'match_fraction':root.match_fraction,
                        'reportable':root.reportable,'point_root_present':True,'direction':root.direction,
                        'status':'stable_root' if root.reportable else 'unstable_root','display_CI':bool(root.reportable)})
    return pd.DataFrame(rows)

def run():
    reference,counts,registration=register()
    baseline,bootstrap,protocol=load_new_bootstrap(reference,registration)
    curve_tables=[];root_tables=[];match_tables=[];draw_tables=[];raw_tables=[];ledger=[];statuses=[]
    for code in ORDER:
        ids=np.flatnonzero(reference.Regime_code.eq(code).to_numpy())
        part=reference.iloc[ids].reset_index(drop=True)
        for j,feature in enumerate(FEATURES):
            values=part[feature].to_numpy(dtype=float);anchors=None
            for bins in BINS:
                args=(values,part,values,baseline[ids,j],bootstrap[:,ids,j])
                raw_curves,raw_roots,raw_matches,raw_draws=zero_crossing_diagnostics(*args,n_bins=bins,min_records=MIN_RECORDS,min_dates=MIN_DATES,min_match_fraction=.8)
                if bins==20:
                    curves,roots,matches,draws=raw_curves,raw_roots,raw_matches,raw_draws
                    anchors=roots.copy()
                else:
                    curves,roots,matches,draws=zero_crossing_diagnostics(*args,n_bins=bins,min_records=MIN_RECORDS,min_dates=MIN_DATES,min_match_fraction=.8,reference_windows=anchors)
                pd.testing.assert_frame_equal(curves,raw_curves,check_exact=True)
                info={'Regime_code':code,'get_season':part.get_season.iloc[0],
                    'feature':feature,'n_bins_requested':bins,'n_regime':len(part),'n_regime_dates':part.Date.nunique()}
                for tables,table in [(curve_tables,curves),(root_tables,roots),(match_tables,matches),(draw_tables,draws)]:tables.append(annotate(table,info))
                raw_tables.append(annotate(raw_roots.drop(columns=['matched','total','match_fraction','bootstrap_median','lo95','hi95','reportable']),info))
                ledger.extend(sensitivity_rows(anchors,raw_roots,roots,bins,info))
                statuses.append({**info,**combination_status(curves,raw_roots,roots,bins,anchors)})
                assert curves.n_records.sum()==len(part) and len(draws)==100
    tables={'main_effect_curves.csv':pd.concat(curve_tables,ignore_index=True),
        'thresholds.csv':pd.concat(root_tables,ignore_index=True),
        'root_matching_all_draws.csv':pd.concat(match_tables,ignore_index=True),
        'root_draw_diagnostics.csv':pd.concat(draw_tables,ignore_index=True),
        'resolution_all_baseline_roots.csv':pd.concat(raw_tables,ignore_index=True),
        'root_anchor_sensitivity_complete.csv':pd.DataFrame(ledger),
        'combination_status.csv':pd.DataFrame(statuses)}
    assert len(tables['combination_status.csv'])==48 and len(tables['root_draw_diagnostics.csv'])==4800
    forest=forest_rows(tables['thresholds.csv'],tables['combination_status.csv'],counts)
    tables['RH_forest_plot_data.csv']=forest.loc[forest.feature=='Day_RH'].reset_index(drop=True)
    tables['O3_forest_plot_data.csv']=forest.loc[forest.feature=='CO3'].reset_index(drop=True)
    for name,table in tables.items():csv(table,OUT/name)
    caption=('同一全量PM₂.₅条件模型在原K-means八类气象条件中的相对湿度与O₃精确主效应零点。'
        '类别沿用分季节物理气象聚类，未重新聚类或按类训练模型；全部115891条联合有效站点日均纳入且未做站点平均。'
        '每类按固定参考变量分位数分20箱，15/25箱与该类20箱固定锚窗比较；每箱至少30条记录、10个独立日期。'
        '主效应为同一个全量模型及100次真实日期块重拟合模型的精确SHAP交互矩阵对角项，不按类重新定中心。'
        '实心点及横线表示原20箱曲线点根与匹配根2.5%–97.5%区间，要求100次中至少80次在固定窗口出现唯一同向点根；'
        '不稳定点根用空心点且不绘制其区间，无点根类别在状态栏标记，未指定虚构的阈值横坐标。'
        '多根全部保留，未匹配和无零点均记录；匹配区间条件于固定类别标签与固定超参数，不含重新聚类及重新选参不确定性。'
        '零点表示相对于全量模型SHAP背景的贡献换向；类别间差异不能视为各类单独拟合机制或因果阈值。'
        '曲线附图阴影为逐箱点位95%百分位区间，不是同时置信带。')
    (OUT/'figure_caption.txt').write_text(caption,encoding='utf-8')
    save(OUT/'complete.json',{'status':'complete','signature':protocol['signature'],'registration_signature':registration['signature'],
        'same_full_model':True,'fixed_regime_labels':True,'reference_rows':115891,'regimes':8,'combinations':48,
        'bootstrap_draws':100,'new_model_fits':0,'new_clustering_runs':0,
        'files':{name:sha(OUT/name) for name in [*tables,'figure_caption.txt']}})
    import beijing_regime_thresholds_audit_v3 as audit
    audit.run()
    print('REGIME_THRESHOLDS_COMPLETE_AND_AUDITED',115891,8,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if args.run:run()
    else:
        _,counts,_=register();print(json.dumps({'status':'registered_only','group_n':counts[['Regime_code','n_reference']].to_dict('records'),
            'total':int(counts.n_reference.sum()),'bootstrap_effects_read':False,'model_fits':0},ensure_ascii=True),flush=True)
