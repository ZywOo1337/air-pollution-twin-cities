"""One-shot paired date-block intervals for already independently audited fits.

No model replay, GPU call, training, reselection, or large OOF long-table load.
"""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_evaluation_v2 as E
import pandas as pd
import numpy as np
OUT=ROOT/'outputs/beijing_optimization_20261117/secondary_controls'

def joined_partitions(index,mask,bindings):
    chosen=index.loc[mask].sort_values('outer_year')
    assert chosen.outer_year.tolist()==list(range(2018,2025))
    frames=[]
    for r in chosen.to_dict('records'):
        path=Path(r['path']);assert E.sha(path)==r['sha256']
        f=pd.read_parquet(path);f.Date=pd.to_datetime(f.Date).dt.as_unit('ns')
        assert len(f)==r['n'] and f.custom_year.eq(r['outer_year']).all()
        assert not f.duplicated(E.KEYS).any()
        assert np.isfinite(f[['reference_prediction','new_prediction']].to_numpy()).all()
        frames.append(f);bindings[str(path)]={'sha256':r['sha256'],'n':len(f)}
    f=pd.concat(frames,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert f.source_row.is_unique and not f.duplicated(['Date','Site']).any()
    return f.rename(columns={'reference_prediction':'reference','new_prediction':'new'})

def row_intervals(f,description,seasonal,results):
    expected=84367 if description['target']=='CPM' and description['spec']=='weather' else 83893 if description['target']=='CO3' else 82991
    assert len(f)==expected
    subsets=[('all','all',f)]
    if seasonal:subsets += [('season',str(k),z) for k,z in f.groupby('get_season',sort=True)]
    for scope,group,z in subsets:
        for days in [14,7,28]:
            results.append({**description,'scope':scope,'group':group,
                'cohort':'paired_PM_O3_82991' if len(f)==82991 else 'all_route_valid_OOF',
                **E.paired_ci(z,description['target'],days)})

def old_PM_predictions(bindings):
    pieces=[]
    for year in range(2018,2025):
        folder=E.OLD/'outer'/str(year)/'CPM__weather'
        path=folder/'OOF_predictions.parquet';seal=E.read(folder/'complete.json')
        assert E.sha(path)==seal['artifact_sha256'][path.name]
        f=pd.read_parquet(path,columns=E.KEYS+['CPM','pred_xgb_global'])
        f.Date=pd.to_datetime(f.Date).dt.as_unit('ns');pieces.append(f)
        bindings[str(path)]={'sha256':E.sha(path),'n':len(f),'archived_native_CPU_reference':True}
    f=pd.concat(pieces,ignore_index=True).sort_values('source_row').reset_index(drop=True)
    assert len(f)==84367 and f.source_row.is_unique
    return f

def main():
    p=E.read(OUT/'protocol.json');audit=E.read(OUT/'independent_audit.json');complete=E.read(OUT/'complete.json')
    assert audit['status']=='passed' and audit['protocol_signature']==p['signature']==complete['protocol_signature']
    assert audit['frozen_plan_signature']==complete['frozen_plan_signature']
    assert audit['same_train_test_rows_and_weights_verified'] and audit['all_model_tree_counts_and_features_verified']
    assert audit['secondary_complete_sha256']==E.sha(OUT/'complete.json')
    assert E.sha(OUT/'paired_OOF_index.csv')==complete['paired_index_sha256']
    assert E.read(E.OUT/'independent_evaluation_complete.json')['status']=='passed'
    index=pd.read_csv(OUT/'paired_OOF_index.csv');assert len(index)==154
    rows=[];bindings={};comparisons=[]
    for family in ['physics_minus8','chemical_minus_O3']:
        for context in sorted(index.loc[index.family.eq(family),'context'].unique()):
            mask=index.family.eq(family)&index.context.eq(context)
            part=index.loc[mask];assert part.seed.nunique()==1 and part.target.nunique()==1 and part.spec.nunique()==1
            f=joined_partitions(index,mask,bindings)
            d={'contrast':'matched_physics8_information' if family=='physics_minus8' else 'matched_O3_information_after_CO_NO2_SO2',
                'family':family,'context':context,'route':part.route.iloc[0],'seed':int(part.seed.iloc[0]),
                'target':part.target.iloc[0],'spec':part.spec.iloc[0],
                'reference_definition':'matched reduced inputs using enhanced-model choice',
                'new_definition':'primary enhanced inputs using identical choice',
                'same_parameters_rounds_weights_train_test':True,'same_random_seed_between_pair':True,
                'no_reselection':True,'information_set_difference':'8 physical variables' if family=='physics_minus8' else 'same-day O3',
                'selection_conditioning':'parameters and rounds fixed at enhanced-model selection; not independent reduced-model optimization'}
            row_intervals(f,d,True,rows);comparisons.append(d)
            print('SECONDARY_MATCHED_INTERVALS',family,context,len(f),flush=True)
            del f;gc.collect()
    for context in sorted(index.loc[index.family.eq('seed_selected_vs_uniform'),'context'].unique()):
        for seed in p['extra_seeds']:
            mask=index.family.eq('seed_selected_vs_uniform')&index.context.eq(context)&index.seed.eq(seed)
            part=index.loc[mask];f=joined_partitions(index,mask,bindings)
            d={'contrast':'selected_vs_uniform_at_extra_seed','family':'seed_selected_vs_uniform','context':context,
                'route':'selected_vs_uniform','seed':seed,'target':part.target.iloc[0],'spec':part.spec.iloc[0],
                'reference_definition':'uniform frozen choice at extra seed','new_definition':'selected frozen choice at same extra seed',
                'same_parameters_rounds_weights_train_test':False,'same_random_seed_between_pair':True,'no_reselection':True,
                'information_set_difference':'none; per-route choices may differ',
                'selection_conditioning':'each route retains its original selected parameters/rounds/policy; random seed is changed without reselection'}
            row_intervals(f,d,False,rows);comparisons.append(d)
            print('SECONDARY_SEED_ROUTE_INTERVALS',context,seed,len(f),flush=True)
            del f;gc.collect()
    old=old_PM_predictions(bindings)
    for seed in p['extra_seeds']:
        mask=index.family.eq('seed_replay')&index.context.eq('CPM__weather__shared39')&index.route.eq('uniform')&index.seed.eq(seed)
        f=joined_partitions(index,mask,bindings)
        pd.testing.assert_frame_equal(f[E.KEYS],old[E.KEYS],check_exact=True)
        np.testing.assert_array_equal(f.CPM,old.CPM)
        f['reference']=old.pred_xgb_global.to_numpy()
        d={'contrast':'new_uniform_extra_seed_pipeline_vs_original_CPU','family':'seed_uniform_vs_original_CPU',
            'context':'CPM__weather__shared39','route':'uniform','seed':seed,'target':'CPM','spec':'weather',
            'reference_definition':'archived original CPU weather XGB','new_definition':'new uniform frozen choice at extra seed',
            'same_parameters_rounds_weights_train_test':False,'same_random_seed_between_pair':False,'no_reselection':True,
            'information_set_difference':'same39 plus station inputs; pipeline/budget/backend and seed differ',
            'selection_conditioning':'new uniform selection fixed; comparison is complete pipeline difference, not isolated backend or seed effect'}
        row_intervals(f,d,False,rows);comparisons.append(d)
        print('SECONDARY_SEED_CPU_REFERENCE_INTERVALS',seed,len(f),flush=True)
        del f;gc.collect()
    frame=pd.DataFrame(rows);assert len(comparisons)==12 and len(frame)==84
    path=OUT/'paired_gain_CI.csv';tmp=path.with_suffix('.csv.part')
    frame.to_csv(tmp,index=False,encoding='utf-8-sig',float_format='%.12g');tmp.replace(path)
    E.save(OUT/'paired_gain_CI_read_only_audit.json',{'status':'passed','no_GPU_no_model_replay_no_training':True,
        'no_large_OOF_long_table_loaded':True,'secondary_independent_audit_sha256':E.sha(OUT/'independent_audit.json'),
        'secondary_protocol_sha256':E.sha(OUT/'protocol.json'),'secondary_protocol_signature':p['signature'],
        'secondary_index_sha256':E.sha(OUT/'paired_OOF_index.csv'),'secondary_frozen_plan_sha256':E.sha(OUT/'frozen_plan.json'),
        'primary_independent_audit_sha256':E.sha(E.OUT/'independent_evaluation_complete.json'),
        'interval_procedure_sha256':E.sha(E.__file__),'evaluation_script_sha256':E.sha(__file__),
        'paired_gain_CI_sha256':E.sha(path),'n_comparisons':len(comparisons),'n_interval_rows':len(frame),
        'n_secondary_paired_partitions_read':sum(not v.get('archived_native_CPU_reference',False) for v in bindings.values()),
        'n_archived_CPU_partitions_read':7,'block_days':[14,7,28],'repeats':2000,
        'gain_direction':'positive = RMSE(reference) - RMSE(new); chemical fixed-deletion differs from independently tuned route comparison',
        'prediction_partition_bindings':bindings,'comparisons':comparisons})
    print('SECONDARY_PAIRED_INTERVALS_COMPLETE',len(frame),flush=True)

if __name__=='__main__':main()
