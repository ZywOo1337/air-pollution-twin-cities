# Precision-only compatible independent audit; original v3 remains frozen.
"""Independent keys, bin medians, root/match and complete-ledger audit.

This auditor does not call the producer's postprocessing or SHAP-root helpers.
It reads only the NEW audited bootstrap and replays each fixed-label curve.
"""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_regime_thresholds_v3 as p
import numpy as np
import pandas as pd

def arrsha(a):return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
def flags(series):return series.astype(str).str.lower().isin(['true','1'])
def close(a,b):np.testing.assert_allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=2e-10,atol=2e-8,equal_nan=True)

def find_roots(x,y):
    """Scan supported runs and neighboring NONZERO knots independently."""
    result=[];i=0
    while i<len(x):
        if not (np.isfinite(x[i]) and np.isfinite(y[i])):i+=1;continue
        start=i
        while i+1<len(x) and np.isfinite(x[i+1]) and np.isfinite(y[i+1]):i+=1
        end=i;nonzero=[k for k in range(start,end+1) if y[k]!=0]
        for a,b in zip(nonzero[:-1],nonzero[1:]):
            if y[a]*y[b]>=0:continue
            direction='negative_to_positive' if y[a]<0 else 'positive_to_negative'
            if b-a==1:
                value=(x[a]*y[b]-x[b]*y[a])/(y[b]-y[a]);lo=hi=value;kind='linear'
            elif b-a==2:value=lo=hi=x[a+1];kind='exact_zero'
            else:value=np.nan;lo=x[a+1];hi=x[b-1];kind='zero_plateau'
            result.append({'root_kind':kind,'direction':direction,'threshold':value,'zero_left':lo,'zero_right':hi,
                'window_left':x[max(start,a-1)],'window_right':x[min(end,b+1)],'window_right_closed':True})
        i+=1
    return result

def separate(roots):
    roots=[dict(r) for r in roots]
    for a,b in zip(roots[:-1],roots[1:]):
        if a['window_right']>=b['window_left']:
            midpoint=(a['zero_right']+b['zero_left'])/2
            a['window_right']=min(a['window_right'],midpoint);b['window_left']=max(b['window_left'],midpoint)
            if a['window_right']==b['window_left']:a['window_right_closed']=False
    return roots

def contained(root,window):
    if root['zero_right']<window['window_left']:return False
    return root['zero_left']<window['window_right'] or (window['window_right_closed'] and root['zero_left']==window['window_right'])

def expected_candidates(raw,anchors=None):
    if anchors is None:
        return [{**r,'candidate_id':j,'anchor_id_20':np.nan} for j,r in enumerate(separate(raw),1)]
    result=[]
    for window in anchors:
        if window['root_kind']=='zero_plateau':continue
        hits=[r for r in raw if contained(r,window)]
        if len(hits)!=1 or hits[0]['root_kind']=='zero_plateau' or hits[0]['direction']!=window['direction']:continue
        r=dict(hits[0]);r.update(window_left=window['window_left'],window_right=window['window_right'],
            window_right_closed=window['window_right_closed'],anchor_id_20=window['candidate_id'],candidate_id=len(result)+1)
        result.append(r)
    return result

def expected_matches(x,curves,candidates):
    rows=[];draws=[]
    for draw,curve in enumerate(curves,1):
        roots=find_roots(x,curve);points={j for j,r in enumerate(roots) if r['root_kind']!='zero_plateau'}
        finite=np.isfinite(curve);segment=bool(np.any(finite[:-1]&finite[1:]));covered=set();matched=0
        for candidate in candidates:
            hits=[j for j,r in enumerate(roots) if contained(r,candidate)];covered.update(hits);value=np.nan
            if candidate['root_kind']=='zero_plateau':reason='baseline_zero_plateau'
            elif not hits:reason='no_crossing_in_window' if segment else 'no_supported_segment'
            elif len(hits)>1:reason='multiple_crossings_in_window'
            elif roots[hits[0]]['root_kind']=='zero_plateau':reason='draw_zero_plateau'
            elif roots[hits[0]]['direction']!=candidate['direction']:reason='direction_mismatch'
            else:reason='matched';value=roots[hits[0]]['threshold'];matched+=1
            rows.append({'draw':draw,'candidate_id':candidate['candidate_id'],'matched_value':value,'reason':reason})
        draws.append({'draw':draw,'n_finite_knots':int(finite.sum()),'n_point_roots':len(points),'n_zero_plateaus':len(roots)-len(points),
            'n_matched':matched,'n_missing_candidates':sum(r['root_kind']!='zero_plateau' for r in candidates)-matched,
            'n_unmatched_point_roots':len(points)-matched,'n_new_point_roots_outside_windows':len(points-covered)})
    return pd.DataFrame(rows,columns=['draw','candidate_id','matched_value','reason']),pd.DataFrame(draws)

def check_numeric_rows(actual,expected,columns):
    assert len(actual)==len(expected)
    for field in columns:close(actual[field],expected[field])

def run():
    out=p.OUT;registration=json.loads((out/'registration.json').read_text(encoding='utf-8'))
    amendment=json.loads((out/'audit_precision_amendment_v4.json').read_text(encoding='utf-8'))
    assert p.sha(__file__)==amendment['auditor_v4_sha256']
    assert p.sha(ROOT/'analysis/beijing_regime_thresholds_audit_v3.py')==amendment['original_auditor_v3_sha256']
    assert p.sha(out/'registration.json')==amendment['original_registration_sha256']
    assert p.sha(p.PARENT/'bootstrap_exact_shap.npz')==amendment['new_bootstrap_arrays_sha256']
    resolved=json.loads((out/'resolved_input_protocol.json').read_text(encoding='utf-8'))
    complete=json.loads((out/'complete.json').read_text(encoding='utf-8'))
    assert complete['status']=='complete' and complete['signature']==resolved['signature']
    assert complete['registration_signature']==registration['signature']
    for name,expected in complete['files'].items():assert p.sha(out/name)==expected
    for name,expected in registration['dependencies_sha256'].items():assert p.sha(name)==expected
    assert p.sha(p.source.SOURCE)==registration['source_sha256'] and p.sha(p.LABELS)==registration['labels_sha256']
    # Reconstruct raw source-row IDs independently, then align fixed labels by
    # Date+Site. Do not call source.prepare or producer.source_reference.
    fields=['Date','Site','custom_year','get_season','CPM','CO3','Day_RH']
    raw=pd.read_parquet(p.source.SOURCE,columns=fields).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    raw.Date=pd.to_datetime(raw.Date).dt.as_unit('ns');raw.insert(0,'source_row',np.arange(len(raw),dtype=np.int64))
    labels=pd.read_parquet(p.LABELS,columns=['Date','Site','source_station_day_id','Regime_code','Regime_description'])
    labels.Date=pd.to_datetime(labels.Date).dt.as_unit('ns')
    reference=raw.merge(labels,on=['Date','Site'],how='left',sort=False,validate='one_to_one')
    assert len(reference)==127225 and reference.Regime_code.notna().all()
    np.testing.assert_array_equal(reference.source_station_day_id.to_numpy(),reference.source_row.to_numpy()+1)
    reference=reference.loc[reference.CPM.notna()&reference.CO3.notna()].reset_index(drop=True)
    fixed=pd.read_parquet(out/'fixed_regime_reference.parquet')
    pd.testing.assert_frame_equal(reference[fixed.columns],fixed,check_exact=True)
    assert len(fixed)==115891 and set(fixed.Regime_code)==set(p.ORDER)
    assert arrsha(fixed.source_row.to_numpy(dtype=np.int64))==registration['reference_source_rows_sha256']
    assert arrsha(fixed.Regime_code.to_numpy(dtype='U6'))==registration['fixed_regime_labels_sha256']
    support=pd.read_csv(out/'regime_reference_support.csv')
    assert len(support)==8 and support.n_reference.sum()==115891 and support.n_full_cluster_rows.sum()==127225
    parent=p.PARENT
    assert p.sha(parent/'protocol.json')==resolved['parent_protocol_sha256']
    assert p.sha(parent/'bootstrap_audit.json')==resolved['parent_bootstrap_audit_sha256']
    assert p.sha(parent/'selection_adapter_audit.json')==resolved['parent_adapter_audit_sha256']
    assert p.sha(parent/'bootstrap_exact_shap.npz')==resolved['new_bootstrap_arrays_sha256']
    with np.load(parent/'bootstrap_exact_shap.npz') as arrays:
        np.testing.assert_array_equal(arrays['source_rows'],fixed.source_row)
        np.testing.assert_array_equal(arrays['feature_names'],np.asarray(['Day_RH','CO3']))
        baseline=arrays['baseline_main'];bootstrap=arrays['bootstrap_main']
        assert baseline.shape==(115891,2) and bootstrap.shape==(100,115891,2)
        assert np.isfinite(baseline).all() and np.isfinite(bootstrap).all()
        assert arrsha(baseline)==resolved['baseline_main_values_sha256'] and arrsha(bootstrap)==resolved['bootstrap_main_values_sha256']
    tables={name:pd.read_csv(out/name) for name in ['main_effect_curves.csv','thresholds.csv','root_matching_all_draws.csv',
        'root_draw_diagnostics.csv','resolution_all_baseline_roots.csv','root_anchor_sensitivity_complete.csv','combination_status.csv']}
    checks=[];all_expected_roots={}
    for code in p.ORDER:
        ids=np.flatnonzero(fixed.Regime_code.eq(code).to_numpy());part=fixed.iloc[ids]
        count=support.loc[support.Regime_code==code].iloc[0]
        assert count.n_reference==len(part) and count.n_dates==part.Date.nunique()
        assert count.source_rows_sha256==arrsha(part.source_row.to_numpy(dtype=np.int64))
        for j,feature in enumerate(['Day_RH','CO3']):
            values=part[feature].to_numpy(dtype=float);anchors=None
            for bins in [20,15,25]:
                selected={name:table.loc[(table.Regime_code==code)&(table.feature==feature)&table.n_bins_requested.eq(bins)].reset_index(drop=True)
                    for name,table in tables.items()}
                curves=selected['main_effect_curves.csv'].sort_values('bin').reset_index(drop=True)
                cuts=np.unique(np.quantile(values,np.arange(1,bins)/bins));cuts=cuts[(cuts>values.min())&(cuts<values.max())]
                assigned=np.searchsorted(cuts,values,side='left');edges=np.r_[-np.inf,cuts,np.inf]
                assert len(curves)==len(cuts)+1
                y=np.full(len(curves),np.nan);x=np.full(len(curves),np.nan);draw_y=np.full((100,len(curves)),np.nan)
                expected_knots=[]
                for b in range(len(curves)):
                    mask=assigned==b;n=int(mask.sum());dates=int(part.Date.iloc[np.flatnonzero(mask)].nunique());supported=n>=30 and dates>=10
                    x[b]=np.median(values[mask]) if n else np.nan
                    if supported:
                        y[b]=np.median(baseline[ids[mask],j].astype(np.float64));draw_y[:,b]=np.median(bootstrap[:,ids[mask],j].astype(np.float64),axis=1)
                        lo,mid,hi=np.quantile(draw_y[:,b],[.025,.5,.975])
                    else:lo=mid=hi=np.nan
                    expected_knots.append({'bin':b+1,'bin_left':edges[b],'bin_right':edges[b+1],'n_records':n,'n_dates':dates,'supported':supported,
                        'x_median':x[b],'baseline_median':y[b],'bootstrap_lo95':lo,'bootstrap_median':mid,'bootstrap_hi95':hi,
                        'bootstrap_valid_draws':100 if supported else 0,'n_outside_training_range':0})
                expected_knots=pd.DataFrame(expected_knots)
                check_numeric_rows(curves,expected_knots,[c for c in expected_knots if c!='supported'])
                np.testing.assert_array_equal(flags(curves.supported),expected_knots.supported)
                assert curves.n_records.sum()==len(part)
                raw_roots=find_roots(x,y);expected=expected_candidates(raw_roots,None if bins==20 else anchors)
                if bins==20:anchors=expected
                roots=selected['thresholds.csv'].sort_values('candidate_id').reset_index(drop=True)
                assert len(roots)==len(expected)
                raw_table=selected['resolution_all_baseline_roots.csv'].sort_values('candidate_id').reset_index(drop=True)
                unanchored=expected_candidates(raw_roots)
                assert len(raw_table)==len(unanchored)
                for actual_root,expected_root in [(row,e) for row,e in zip(raw_table.to_dict('records'),unanchored)]+[(row,e) for row,e in zip(roots.to_dict('records'),expected)]:
                    for field in ['root_kind','direction']:assert actual_root[field]==expected_root[field]
                    for field in ['candidate_id','threshold','zero_left','zero_right','window_left','window_right','anchor_id_20']:close(actual_root[field],expected_root[field])
                    assert bool(actual_root['window_right_closed'])==bool(expected_root['window_right_closed'])
                em,ed=expected_matches(x,draw_y,expected)
                am=selected['root_matching_all_draws.csv'].sort_values(['draw','candidate_id']).reset_index(drop=True)
                em=em.sort_values(['draw','candidate_id']).reset_index(drop=True)
                assert len(am)==100*len(expected)
                check_numeric_rows(am,em,['draw','candidate_id','matched_value'])
                np.testing.assert_array_equal(am.reason.to_numpy(),em.reason.to_numpy())
                ad=selected['root_draw_diagnostics.csv'].sort_values('draw').reset_index(drop=True)
                check_numeric_rows(ad,ed,list(ed))
                for root in roots.to_dict('records'):
                    matched=em.loc[(em.candidate_id==root['candidate_id'])&em.reason.eq('matched'),'matched_value'].to_numpy()
                    assert root['total']==100 and root['matched']==len(matched)
                    close(root['match_fraction'],len(matched)/100)
                    assert bool(root['reportable'])==(len(matched)>=80)
                    if len(matched):close([root['lo95'],root['bootstrap_median'],root['hi95']],np.quantile(matched,[.025,.5,.975]))
                    else:assert np.isnan([root['lo95'],root['bootstrap_median'],root['hi95']]).all()
                status=selected['combination_status.csv'];assert len(status)==1
                row=status.iloc[0]
                assert row.effective_bins==len(curves) and row.supported_bins==flags(curves.supported).sum()
                assert row.raw_baseline_roots==len(raw_roots) and row.raw_baseline_point_roots==sum(r['root_kind']!='zero_plateau' for r in raw_roots)
                assert row.anchored_candidate_roots==len(roots) and row.anchored_point_roots==int(roots.root_kind.ne('zero_plateau').sum())
                assert row.stable_point_roots==int(flags(roots.reportable).sum())
                ledger=selected['root_anchor_sensitivity_complete.csv']
                assert len(ledger)==max(1,len(anchors))
                if not anchors:assert ledger.status.eq('no_20_bin_baseline_anchor').all()
                else:
                    for anchor in anchors:
                        l=ledger.loc[ledger.anchor_id_20==anchor['candidate_id']];assert len(l)==1
                        if anchor['root_kind']=='zero_plateau':assert l.iloc[0].status=='baseline20_zero_plateau_no_point_threshold'
                        linked=roots.loc[roots.candidate_id.eq(anchor['candidate_id'])] if bins==20 else roots.loc[roots.anchor_id_20.eq(anchor['candidate_id'])]
                        if len(linked) and anchor['root_kind']!='zero_plateau':
                            for field in ['threshold','matched','total','match_fraction','lo95','hi95']:close(l.iloc[0][field],linked.iloc[0][field])
                            assert bool(l.iloc[0].reportable)==bool(linked.iloc[0].reportable)
                checks.append({'Regime_code':code,'feature':feature,'n_bins_requested':bins,'n_regime':len(part),'n_dates':part.Date.nunique(),
                    'effective_bins':len(curves),'supported_bins':int(flags(curves.supported).sum()),'point_candidates':int(roots.root_kind.ne('zero_plateau').sum()),
                    'stable_point_roots':int(flags(roots.reportable).sum()),'all100_draws_replayed':True})
                if bins==20:all_expected_roots[(code,feature)]=roots
    assert len(checks)==48 and len(tables['root_draw_diagnostics.csv'])==4800 and len(tables['combination_status.csv'])==48
    for feature,filename in [('Day_RH','RH_forest_plot_data.csv'),('CO3','O3_forest_plot_data.csv')]:
        forest=pd.read_csv(out/filename);assert set(forest.Regime_code)==set(p.ORDER)
        for code in p.ORDER:
            f=forest.loc[forest.Regime_code==code];r=all_expected_roots[(code,feature)]
            r=r.loc[r.root_kind.ne('zero_plateau')].reset_index(drop=True)
            assert len(f)==max(1,len(r))
            if len(r):
                f=f.sort_values('candidate_id').reset_index(drop=True)
                check_numeric_rows(f,r,['candidate_id','threshold','lo95','hi95','matched','total','match_fraction'])
                assert flags(f.point_root_present).all()
                np.testing.assert_array_equal(flags(f.reportable),flags(r.reportable))
                np.testing.assert_array_equal(flags(f.display_CI),flags(r.reportable))
            else:
                assert not flags(f.point_root_present).any() and not flags(f.display_CI).any()
                assert f[['threshold','lo95','hi95','match_fraction']].isna().all().all()
    p.csv(pd.DataFrame(checks),out/'independent_audit_combinations.csv')
    summary={'status':'passed','signature':resolved['signature'],'registration_signature':registration['signature'],
        'reference_rows':115891,'regimes':8,'sum_group_n':int(support.n_reference.sum()),'feature_bin_combinations':48,
        'draw_replays':4800,'actual_new_model_refits_reused':100,'additional_model_fits':0,'reclustering_runs':0,
        'independent_recalculation':'Raw Date+Site/source_row reconstruction, fixed quantile bins, all medians/percentiles, independent supported-run roots and per-draw reasons; no root helper reused.',
        'fixed_class_labels':True,'all_absent_unstable_multiroot_cases_retained':True,
        'no_invented_threshold_for_absent_root':True,'auditor_sha256':p.sha(__file__),
        'parent_bootstrap_arrays_sha256':resolved['new_bootstrap_arrays_sha256']}
    summary.update(precision_compatibility='v4_float64_statistical_replay',
        precision_amendment_sha256=p.sha(out/'audit_precision_amendment_v4.json'),
        original_auditor_v3_sha256=amendment['original_auditor_v3_sha256'],
        original_failure_log_sha256=amendment['original_failure_log_sha256'],
        original_arrays_and_statistical_tables_unchanged=True,
        numeric_comparison_tolerances_unchanged=True)
    p.save(out/'independent_audit.json',summary)
    print(json.dumps(summary,ensure_ascii=True),flush=True)

if __name__=='__main__':run()
