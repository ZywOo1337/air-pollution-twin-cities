"""Independent read-only reconstruction of locked stage-three observations and controls."""
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import ROOT, SOURCE
import numpy as np
import pandas as pd

OUT = ROOT / 'outputs/changsha_stage2_stage3_20261111/第三步个例'
KEYS = ['source_excel_row', 'Date', 'Site']
CATEGORIES = ['humid_pm', 'photo_o3', 'compound']
PREFIX = {'humid_pm': 'HUM', 'photo_o3': 'SUN', 'compound': 'DUAL'}
FIELDS = {'humid_pm': ['ws_median','BLH_median','T_median','SSR_median'],
          'photo_o3': ['ws_median','BLH_median','RH_median'],
          'compound': ['ws_median','BLH_median','T_median','RH_median']}
TARGETS = {'humid_pm': ['PM_percentile_median'], 'photo_o3': ['O3_percentile_median'],
           'compound': ['PM_percentile_median','O3_percentile_median']}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name, dates=()):
    return pd.read_csv(OUT/name,parse_dates=list(dates),float_precision='round_trip')
def mode(values):
    counts=Counter(values)
    return min(counts,key=lambda x:(-counts[x],str(x)))
def close(a,b): np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-9,equal_nan=True)
def native(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,(pd.Timestamp,Path)):return str(x)
    raise TypeError(type(x).__name__)

def flags(data,q,reference):
    x=data.copy()
    groups=['Site','get_season'] if reference=='all_years' else ['Site','custom_year','get_season']
    for raw,label in [('CPM','PM'),('CO3','O3')]:
        grouped=x.groupby(groups,sort=False,observed=True)[raw]
        x[label+'_threshold']=grouped.transform('quantile',q=q)
        x[label+'_high']=x[raw]>=x[label+'_threshold']
        x[label+'_percentile']=grouped.rank(method='average',pct=True)
    grouped=x.groupby('get_season',observed=True)
    for raw,label in [('Day_RH','RH'),('Day_T2m','T'),('Day_SSR','SSR')]:
        x[label+'_threshold']=grouped[raw].transform('quantile',q=q)
        x[label+'_high']=x[raw]>=x[label+'_threshold']
    x['BLH_threshold']=grouped.Day_BLH.transform('quantile',q=1-q)
    x['BLH_low']=x.Day_BLH<=x.BLH_threshold
    x['humid_pm']=x.valid_weather & x.PM_high & x.RH_high & x.BLH_low
    x['photo_o3']=x.valid_weather & x.O3_high & x.T_high & x.SSR_high
    x['compound']=x.valid_weather & x.PM_high & x.O3_high
    x['humid_compound']=x.compound & x.RH_high
    return x

def daily(x):
    g=x.groupby('Date',sort=True)
    d=g.agg(get_season=('get_season','first'),custom_year=('custom_year','first'),
            n_sites=('Site','nunique'),n_valid_weather=('valid_weather','sum'),
            n_input_flags=('input_flag','sum'))
    d['quality_ok']=(d.n_valid_weather>=8)&(d.n_input_flags==0)
    names={'Wind_speed':'ws','Day_BLH':'BLH','Day_RH':'RH','Day_T2m':'T','Day_SSR':'SSR',
           'CPM':'PM','CO3':'O3','PM_percentile':'PM_percentile','O3_percentile':'O3_percentile'}
    for raw,label in names.items():d[label+'_median']=g[raw].median()
    for c in CATEGORIES+['humid_compound']:d[c+'_fraction']=g[c].sum()/d.n_sites
    d['dominant_regime']=g.Regime_code.agg(mode)
    return d.reset_index()

def event_runs(d,fraction=.5,duration=2):
    result=[]
    for c in CATEGORIES:
        eligible=d[(d.n_sites>=8)&d.quality_ok&(d[c+'_fraction']>=fraction)]
        run=[]
        def append_run(run):
            if len(run)>=duration:
                result.append({'event_id':PREFIX[c]+'-'+run[0].Date.strftime('%Y%m%d'),
                               'category':c,'start':run[0].Date,'end':run[-1].Date,'days':len(run),
                               'custom_year':run[0].custom_year,'get_season':run[0].get_season,
                               'dominant_regime':mode([r.dominant_regime for r in run]),
                               'mean_support_fraction':float(np.mean([getattr(r,c+'_fraction') for r in run]))})
        for row in eligible.itertuples(index=False):
            if run and (row.Date-run[-1].Date!=pd.Timedelta(days=1) or
                        row.custom_year!=run[-1].custom_year or row.get_season!=run[-1].get_season):
                append_run(run);run=[]
            run.append(row)
        append_run(run)
    return result

def disjoint_choices(candidates):
    chosen=[]
    for r in candidates:
        if not any(r['start']<=v['end'] and r['end']>=v['start'] for v in chosen):chosen.append(r)
        if len(chosen)==2:break
    return chosen

def control_windows(d,e):
    case=d[d.Date.between(e['start'],e['end'])]
    assert len(case)==e['days'] and mode(case.dominant_regime)==e['dominant_regime']
    valid=d[(d.custom_year==e['custom_year'])&(d.get_season==e['get_season'])&d.quality_ok&(d.n_sites>=8)]
    fields=FIELDS[e['category']]
    scales=valid[fields].quantile(.75)-valid[fields].quantile(.25)
    if not np.isfinite(scales).all() or (scales<=0).any():return [],[],[]
    median=case[fields].median()
    case_composition=Counter(case.dominant_regime)
    valid=valid[~valid.Date.between(e['start']-pd.Timedelta(days=2),e['end']+pd.Timedelta(days=2))].set_index('Date',drop=False)
    valid_dates=set(valid.index)
    candidates=[]
    for start in valid.index:
        dates=pd.date_range(start,periods=e['days'])
        if not set(dates).issubset(valid_dates):continue
        w=valid.loc[dates]
        if mode(w.dominant_regime)!=e['dominant_regime']:continue
        if not w[TARGETS[e['category']]].median().le(.5).all():continue
        if e['category']=='compound' and not w.compound_fraction.le(.2).all():continue
        weather=w[fields]
        if not np.isfinite(weather.to_numpy()).all():continue
        delta=(weather.median()-median)/scales
        l2=float(np.sqrt(np.square(delta.to_numpy()).sum()))
        composition=Counter(w.dominant_regime)
        l1=sum(abs(case_composition[k]/len(case)-composition[k]/len(w)) for k in case_composition.keys()|composition.keys())
        candidates.append({'start':dates[0],'end':dates[-1],'l2':l2,'l1':l1,'distance':l2+l1,
                           'delta':delta.to_dict()})
    candidates.sort(key=lambda r:(r['distance'],r['start']))
    strict=disjoint_choices([r for r in candidates if r['l2']<=2 and r['l1']<=1])
    relaxed=disjoint_choices([r for r in candidates if r['l2']<=2.5 and r['l1']<=1.5])
    return strict,relaxed,candidates

def main():
    started=perf_counter()
    metadata_path=OUT/'第三步计算元数据_v2.json'
    if not metadata_path.exists():raise ValueError('Completed screening metadata is required; audit does not run screening.')
    m=json.loads(metadata_path.read_text(encoding='utf-8'))
    p=json.loads((OUT/'第三步预冻结协议_v2.json').read_text(encoding='utf-8'))
    assert sha(OUT/'第三步预冻结协议_v2.json')==m['protocol_sha256']
    for record in m['input_fingerprints'].values():assert sha(record['path'])==record['sha256']
    for name,h in m['output_sha256'].items():assert sha(OUT/name)==h
    gate=json.loads(Path(m['gate_path']).read_text(encoding='utf-8'))
    assert sha(m['gate_path'])==m['gate_sha256'] and gate['allow_observational_screening'] is True
    assert sha(m['verified_oof_path'])==m['verified_oof_sha256']==gate['oof_keys_sha256']
    assert m['actual_WRF_runs']==0 and m['selection_uses_SHAP_or_model_errors'] is False
    data=pd.read_csv(SOURCE,parse_dates=['Date'],float_precision='round_trip').sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    raw_columns=data.columns.tolist()
    saved_rows=read('逐站逐日判定.csv',['Date'])
    assert len(data)==len(saved_rows)==35646 and data.Site.nunique()==10 and data.Date.nunique()==3600
    pd.testing.assert_frame_equal(data[raw_columns],saved_rows[raw_columns],check_dtype=False,check_exact=True)
    qc=pd.read_csv(m['input_fingerprints']['quality_flags']['path'])
    data['input_flag']=data.source_excel_row.isin(qc.source_excel_row)
    data['valid_weather']=data.Day_RH.between(0,100)&data.Day_BLH.gt(0)&data.Day_SSR.ge(0)
    data['valid_weather']&=np.isfinite(data[['Wind_speed','Day_BLH','Day_RH','Day_T2m','Day_SSR','CPM','CO3']]).all(axis=1)
    oof=pd.read_csv(m['verified_oof_path'],parse_dates=['Date'],float_precision='round_trip')
    fixed=data[data.custom_year.between(2018,2024)][KEYS].sort_values('source_excel_row').reset_index(drop=True)
    pd.testing.assert_frame_equal(oof[KEYS].sort_values('source_excel_row').reset_index(drop=True),fixed,check_dtype=False)
    assert len(oof)==24974
    data['has_dual_target_oof']=data.source_excel_row.isin(oof.source_excel_row)
    flagged=flags(data,.75,'all_years')
    compare=[c for c in flagged if c not in raw_columns]
    pd.testing.assert_frame_equal(flagged[compare],saved_rows[compare],check_dtype=False,check_exact=True)
    d=daily(flagged)
    saved_daily=read('逐日个例判定.csv',['Date'])
    pd.testing.assert_frame_equal(d,saved_daily[d.columns],check_dtype=False,rtol=2e-10,atol=2e-9)
    primary=event_runs(d)
    assert len(primary)==150 and dict(Counter(e['category'] for e in primary))=={'humid_pm':11,'photo_o3':72,'compound':67}
    saved_events=read('全部连续候选过程.csv',['start','end','peak_date']).set_index('event_id')
    for e in primary:
        r=saved_events.loc[e['event_id']]
        for key in ['category','start','end','days','custom_year','get_season','dominant_regime']:assert r[key]==e[key]
        close(r.mean_support_fraction,e['mean_support_fraction'])
    saved_sensitivity=read('筛选规则敏感性.csv')
    saved_overlaps=read('候选过程敏感性逐项.csv')
    lookup=saved_sensitivity.set_index(['reference_mode','quantile','station_fraction','min_days','category'])
    overlap_lookup=saved_overlaps.set_index(['event_id','reference_mode','quantile','station_fraction','min_days'])
    all_coverage={};p90={}
    for reference,q in itertools.product(['all_years','within_year'],[.7,.75,.8,.9]):
        dd=daily(flags(data,q,reference))
        for fraction,duration in itertools.product([.5,.6,.7],[2,3,4]):
            runs=event_runs(dd,fraction,duration)
            for category in CATEGORIES:
                subset=[e for e in runs if e['category']==category]
                row=lookup.loc[(reference,q,fraction,duration,category)]
                assert row.n_events==len(subset) and row.n_core_dates==sum(e['days'] for e in subset)
                if q==.9 and fraction==.5 and duration==2:p90[(reference,category)]=len(subset)
            for e in primary:
                coverage=max((max(0,(min(e['end'],v['end'])-max(e['start'],v['start'])).days+1)/e['days']
                              for v in runs if v['category']==e['category']),default=0.)
                row=overlap_lookup.loc[(e['event_id'],reference,q,fraction,duration)]
                close(row.max_core_coverage,coverage)
                assert bool(row.retained_half_core)==(coverage>=.5)
                all_coverage[(e['event_id'],reference,q,fraction,duration)]=coverage
        print('INDEPENDENT_SENSITIVITY_PASS',reference,q,flush=True)
    assert len(saved_sensitivity)==216 and len(saved_overlaps)==10800
    assert p90[('all_years','humid_pm')]==0 and p90[('within_year','humid_pm')]==1
    p90_table=read('P90事件计数.csv').set_index(['reference_mode','category'])
    for key,value in p90.items():assert p90_table.loc[key,'n_events']==value
    final=read('全部过程资格与优先级.csv',['start','end','peak_date'])
    matches=read('全部过程_严格匹配对照.csv',['event_start','event_end','control_start','control_end'])
    diagnostic=read('匹配对照窗口诊断.csv',['control_start','control_end'])
    assert len(matches)==300 and not matches.duplicated(['event_id','match_rank']).any()
    calculated={};other_event_control_memberships=0
    for e in primary:
        strict,relaxed,candidates=control_windows(d,e)
        r=final[final.event_id==e['event_id']].iloc[0]
        assert r.n_controls_strict==len(strict) and r.n_controls_relaxed_diagnostic==len(relaxed)
        assert r.n_uncaliper_candidate_windows==len(candidates)
        assert r.n_strict_candidate_windows==sum(v['l2']<=2 and v['l1']<=1 for v in candidates)
        assert r.n_relaxed_candidate_windows==sum(v['l2']<=2.5 and v['l1']<=1.5 for v in candidates)
        diag=diagnostic[diagnostic.event_id==e['event_id']]
        assert set(zip(diag.control_start,diag.control_end))=={(v['start'],v['end']) for v in candidates}
        for rank in [1,2]:
            row=matches[(matches.event_id==e['event_id'])&(matches.match_rank==rank)].iloc[0]
            if rank>len(strict):assert row.match_status=='no_match';continue
            v=strict[rank-1]
            assert row.match_status=='matched' and row.control_start==v['start'] and row.control_end==v['end']
            close([row.weather_distance,row.regime_composition_L1,row.matching_distance],[v['l2'],v['l1'],v['distance']])
            for field,delta in v['delta'].items():close(row['delta_IQR_'+field],delta)
            other_event_control_memberships+=int(any(o['event_id']!=e['event_id'] and
                v['start']<=o['end'] and v['end']>=o['start'] for o in primary))
        core=data[data.Date.between(e['start'],e['end'])]
        oof_complete=core.has_dual_target_oof.all()
        yearcov=all_coverage[(e['event_id'],'within_year',.75,.5,2)]
        p80cov=all_coverage[(e['event_id'],'all_years',.8,.5,2)]
        eligible=bool(oof_complete and yearcov>=.5 and len(strict)>=1)
        tier=0 if eligible else 1 if oof_complete and strict else 2 if oof_complete else 3 if strict else 4
        close([r.within_year_P75_core_coverage,r.P80_core_coverage,r.core_oof_record_fraction],
              [yearcov,p80cov,core.has_dual_target_oof.mean()])
        assert r.n_core_records==len(core) and r.n_core_oof_records==int(core.has_dual_target_oof.sum())
        assert bool(r.oof_complete)==bool(oof_complete) and bool(r.eligible_recommendation)==eligible and r.priority_tier==tier
        calculated[e['event_id']]={**e,'eligible':eligible,'tier':tier,'yearcov':yearcov,'p80cov':p80cov,
                                   'ncontrols':len(strict),'n_uncaliper':len(candidates)}
    ordered=sorted(calculated.values(),key=lambda r:(r['category'],r['tier'],-r['yearcov'],-r['p80cov'],
                         -r['ncontrols'],-r['days'],-r['mean_support_fraction'],r['start']))
    assert final.event_id.tolist()==[e['event_id'] for e in ordered]
    expected_status={}
    for category in CATEGORIES:
        accepted=[]
        group=[e for e in ordered if e['category']==category]
        for rank,e in enumerate(group,1):
            assert final.set_index('event_id').loc[e['event_id'],'priority_rank']==rank
            overlap=any(e['start']-pd.Timedelta(days=2)<=v['end']+pd.Timedelta(days=2) and
                        e['end']+pd.Timedelta(days=2)>=v['start']-pd.Timedelta(days=2) for v in accepted)
            status='not_selected'
            if e['eligible'] and not overlap and len(accepted)<4:
                status='recommended' if len(accepted)<2 else 'backup';accepted.append(e)
            expected_status[e['event_id']]=status
    assert final.set_index('event_id').selection_status.to_dict()==expected_status
    for name,status in [('推荐模拟候选.csv','recommended'),('候补模拟候选.csv','backup')]:
        saved=read(name,['start','end','peak_date'])
        pd.testing.assert_frame_equal(saved,final[final.selection_status==status].reset_index(drop=True),check_dtype=False)
    chosen=final[final.selection_status!='not_selected']
    cross_core=[];cross_buffer=[]
    for a,b in itertools.combinations(chosen.itertuples(index=False),2):
        if a.category!=b.category:
            if a.start<=b.end and a.end>=b.start:cross_core.append([a.event_id,b.event_id])
            if a.start-pd.Timedelta(days=2)<=b.end+pd.Timedelta(days=2) and a.end+pd.Timedelta(days=2)>=b.start-pd.Timedelta(days=2):cross_buffer.append([a.event_id,b.event_id])
    for row in final.itertuples(index=False):
        other=chosen[chosen.category!=row.category]
        core='|'.join(v.event_id for v in other.itertuples(index=False) if row.start<=v.end and row.end>=v.start)
        buffer='|'.join(v.event_id for v in other.itertuples(index=False) if row.start-pd.Timedelta(days=2)<=v.end+pd.Timedelta(days=2) and row.end+pd.Timedelta(days=2)>=v.start-pd.Timedelta(days=2))
        assert ('' if pd.isna(row.cross_category_core_overlap_ids) else row.cross_category_core_overlap_ids)==core
        assert ('' if pd.isna(row.cross_category_buffer_overlap_ids) else row.cross_category_buffer_overlap_ids)==buffer
    used=matches[matches.match_status=='matched'].copy()
    shared=used.groupby(['control_start','control_end']).agg(n=('event_id','size'),event_ids=('event_id',lambda x:'|'.join(x)))
    shared=shared[shared.n>1].reset_index()
    chosen_used=used[used.event_id.isin(chosen.event_id)]
    chosen_shared=chosen_used.groupby(['control_start','control_end']).agg(n=('event_id','size'),event_ids=('event_id',lambda x:'|'.join(x)))
    chosen_shared=chosen_shared[chosen_shared.n>1].reset_index()
    preparation=read('WRF-Chem资料准备清单.csv',['event_start','event_end','data_check_start','data_check_end'])
    assert set(preparation.event_id)==set(chosen.event_id)
    assert ((preparation.event_start-preparation.data_check_start).dt.days==4).all()
    assert ((preparation.data_check_end-preparation.event_end).dt.days==2).all()
    for field in [c for c in preparation if c.endswith('_status') and c not in {'simulation_execution_status','selection_status'}]:
        assert preparation[field].eq('待补').all()
    assert not any('SHAP' in c or 'pred_' in c for c in final.columns)
    for name,h in m['output_sha256'].items():assert sha(OUT/name)==h
    assert sha(m['gate_path'])==m['gate_sha256']
    report={
        'status':'PASS_observational_screening_only','audit_script_sha256':sha(__file__),
        'selection_metadata_sha256':sha(metadata_path),'protocol_sha256':m['protocol_sha256'],
        'gate_sha256':m['gate_sha256'],'source_records':35646,'source_sites':10,'source_dates':3600,
        'verified_OOF_keys':24974,'source_values_and_all_keys_unchanged':True,
        'independent_primary_events':150,'category_counts':dict(Counter(e['category'] for e in primary)),
        'independently_recomputed_scenarios':72,'sensitivity_category_rows':216,'sensitivity_overlap_rows':10800,
        'strict_control_slots':300,'strict_matched_slots':len(used),'explicit_no_match_slots':int(matches.match_status.eq('no_match').sum()),
        'events_with_strict_control':int(final.n_controls_strict.ge(1).sum()),
        'events_eligible_recommendation':int(final.eligible_recommendation.sum()),
        'recommended_by_category':final[final.selection_status=='recommended'].category.value_counts().to_dict(),
        'backup_by_category':final[final.selection_status=='backup'].category.value_counts().to_dict(),
        'matching_and_recommendation_reconstructed_without_prediction_or_SHAP_values':True,
        'strict_caliper_and_independent_nonoverlap_control_selection_pass':True,
        'no_automatic_caliper_relaxation_or_forced_quota':True,
        'P90_counts':[{'reference_mode':ref,'category':cat,'n_events':n} for (ref,cat),n in p90.items()],
        'chosen_cross_category_core_overlap_pairs':cross_core,'chosen_cross_category_buffer_overlap_pairs':cross_buffer,
        'all_events_exact_shared_control_windows':shared.to_dict('records'),
        'recommended_backup_exact_shared_control_windows':chosen_shared.to_dict('records'),
        'chosen_P80_zero_coverage_event_ids':chosen.loc[chosen.P80_core_coverage.eq(0),'event_id'].tolist(),
        'all_matched_control_memberships_overlapping_other_primary_event_cores':other_event_control_memberships,
        'simulation_preparation_status':'pending; selected case data-check windows only; controls require parallel preparation',
        'actual_WRF_runs':0,'original_output_hashes_unchanged':True,
        'elapsed_seconds':perf_counter()-started,
    }
    save=OUT/'独立结果核查_v2.json'
    save.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=native),encoding='utf-8')
    lines=['# 第三步独立结果核查 v2','',
           '结论：观察筛选与对照匹配数值核查通过。不是机制、法规或WRF-Chem模拟就绪验收。',
           '',f'源35,646条、10站、3,600日期完整，原数值/原键未改变；实际OOF键24,974条。独立重算150主过程、72规则、216类别计数和10,800逐过程覆盖均一致。',
           '',f'300个对照槽中{len(used)}个严格匹配，{int(matches.match_status.eq("no_match").sum())}个明确无匹配；{int(final.n_controls_strict.ge(1).sum())}个过程至少1严格对照，{int(final.eligible_recommendation.sum())}个过程满足推荐资格。全部严格窗口及贪心取前2互斥对照均独立复算。',
           '',f'推荐{int(final.selection_status.eq("recommended").sum())}个、候补{int(final.selection_status.eq("backup").sum())}个，排序、各自核心±2日互避及不凑数均复现。',
           '', '| 状态 | 类型 | 过程 | 起止 | 日数 | 严格对照 | 年内P75覆盖 | P80覆盖 |',
           '|---|---|---|---|---:|---:|---:|---:|']
    for r in chosen.itertuples(index=False):lines.append(f'| {r.selection_status} | {r.category} | {r.event_id} | {r.start:%Y-%m-%d}—{r.end:%Y-%m-%d} | {r.days} | {r.n_controls_strict} | {r.within_year_P75_core_coverage:.3f} | {r.P80_core_coverage:.3f} |')
    lines.extend(['','HUM-20230205满足预定P75资格，但P80核心覆盖为0，说明其入选对污染百分位规则较敏感，应作为敏感性较弱的观察候选如实披露。',
                  '', '高湿PM的P90连续过程：跨年参考0个、年内参考1个，按实际稀缺保留，没有扩大解释成极端事件配额。',
                  '',f'推荐及候补跨类别核心重叠对为{len(cross_core)}对，扩±2日重叠为{len(cross_buffer)}对；全部过程精确共享对照窗{len(shared)}个，推荐及候补精确共享对照窗{len(chosen_shared)}个。详见JSON。共享/重叠成员关系不视为独立重复。',
                  '',f'全部匹配对照中有{other_event_control_memberships}个成员窗与另一原主过程核心相交；协议允许这种情况，并已核它们仍满足本问题的低目标、同年/季/主导类、质量与卡尺。',
                  '', '筛选重算未读取预测误差或SHAP值。OOF键只用于覆盖资格。所有原输出、gate、协议及源/helper哈希在核查前后保持一致。',
                  '', '资料准备字段仍待补；提前4日/延后2日只是检索窗，不是已证明预热充分。每个匹配control还应具备同样的资料准备记录。本次未运行WRF-Chem，也未确认液相或光化学主导。'])
    (OUT/'独立结果核查_v2.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('STAGE3_INDEPENDENT_AUDIT_PASS',len(primary),len(used),len(chosen),f'seconds={perf_counter()-started:.1f}',flush=True)

if __name__=='__main__':main()
