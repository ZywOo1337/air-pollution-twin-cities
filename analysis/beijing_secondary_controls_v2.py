"""Frozen matched ablations and fixed-selection seed checks for Beijing v2.

Default invocation only freezes the supplementary protocol. --run is required
for any training and is gated on completion of the complete primary v2 run.
"""
from __future__ import annotations
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(name,'1')
from pathlib import Path
import sys,json,hashlib,argparse,gc
from copy import deepcopy
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_optimization_training_v2 as trainer
import numpy as np
import pandas as pd

OUT=ROOT/'outputs/beijing_optimization_20261117/secondary_controls'
SEEDS=[20261117,20261118]
FAMILIES=['physics_minus8','chemical_minus_O3','seed_replay']

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        default=trainer.base.native).encode()).hexdigest()

def frozen_protocol():
    main=trainer.OUT/'protocol.json'
    original=json.loads(main.read_text(encoding='utf-8'))
    body={'version':'beijing-v2-secondary-matched-controls-20261117',
        'producer_sha256':trainer.base.sha(__file__),
        'primary_trainer_sha256':trainer.base.sha(trainer.__file__),
        'primary_protocol_sha256':trainer.base.sha(main),
        'primary_protocol_signature':original['signature'],
        'source_sha256':original['source_sha256'],
        'physics_features_sha256':original['physics_features_sha256'],
        'research_years':trainer.YEARS,'extra_seeds':SEEDS,
        'registration_state':'Supplement written before inspecting any new v2 OOF performance; prior v1 OOF weaknesses were already known.',
        'purpose':'Separate added physical/gas information from tree parameters and fixed-selection random seed variation, not expand the primary search grid.',
        'primary_protocol_unchanged':True,
        'physics_minus8':'For each of3 original target/specs and7 outer years, take physics47 selected candidate, rounds, time policy and seed unchanged; refit corresponding shared39 inputs. All train/test keys and weights must match enhanced reference.21 requested fits.',
        'chemical_minus_O3':'For each of7 outer years, take chemical_plus_O3 selected candidate, rounds, time policy and seed unchanged; refit chemical_controls without O3. PM+O3 observed cohort and gas NaNs retained identically.7 requested fits.',
        'seed_replay':'For3 shared39 global target/specs, each7 years and selected/uniform routes, refit selected configurations at seeds20261117 and20261118. No parameter or round reselection.84 requested routes; identical fitting configurations deduplicated.',
        'deduplication':'A fit identity uses target/spec, ordered feature names, train/test row hashes, training weight hash, effective XGBoost parameters, rounds and seed; scores and candidate names are not additional fitting inputs.',
        'immutable_plan':'After the primary complete marker exists, freeze referenced selection/model/prediction hashes and every required fitting identity before the first supplementary training call.',
        'cohorts':'Use trainer.prepare/masks/weights and exact primary record order; retain all valid held-out station-days. Do not impute target or drop gas-missing rows.',
        'fitting':'Reuse trainer.fit_outer and its GPU lock; same original-concentration squarederror, source data and training cutoffs. No clustering predictors or pollutant histories.',
        'interpretation':'Matched deletion is conditional on parameters selected by the enhanced model. Seed checks hold selection fixed and do not estimate reselection uncertainty.',
        'pair_direction':'For feature ablations reference=matched reduced-input control, new=primary enhanced-input model. For seed replay reference=original seed20261116, new=extra seed. Extra-seed selected vs uniform pairs are also exported.',
        'evaluation':'All source-row keys paired before scoring; original-unit RMSE/MAE/R2/bias, seasonal and yearly outputs. Shared fixed training-side high-value labels and14-day whole-date block CIs belong to the main evaluation pipeline.',
        'runtime_gate':'--run required and all primary contexts must have finished before supplementary GPU training.'}
    assert original['producer_sha256']==body['primary_trainer_sha256']
    body['signature']=digest(body)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Supplementary frozen protocol changed'
    else:trainer.save(path,body)
    return body

def row_hash(values):return hashlib.sha256(np.asarray(values,dtype=np.int64).tobytes()).hexdigest()

def reference(setting,year,strategy):
    folder=trainer.OUT/'outer'/str(year)/setting['context']
    selection_path=folder/'selection.json'
    selection=json.loads(selection_path.read_text(encoding='utf-8'))
    choice=selection['choices'][strategy]
    model_folder=folder/'models'/trainer.model_key(choice,trainer.SEED)
    seal_path=model_folder/'complete.json';seal=json.loads(seal_path.read_text(encoding='utf-8'))
    assert seal['choice']==choice and seal['setting']==setting and seal['seed']==trainer.SEED
    for name,expected in seal['files'].items():assert trainer.base.sha(model_folder/name)==expected
    return {'context':setting['context'],'year':year,'strategy':strategy,'choice':choice,
        'seed':trainer.SEED,'model_folder':str(model_folder),
        'selection_sha256':trainer.base.sha(selection_path),
        'model_sha256':seal['files']['model.ubj'],
        'predictions_sha256':seal['files']['predictions.parquet'],
        'complete_sha256':trainer.base.sha(seal_path)}

def fitting_identity(data,setting,year,choice,seed,ref):
    train,test=trainer.masks(data,setting,year,choice)
    weights=trainer.weights(data,train,year,choice)
    primary_folder=Path(ref['model_folder'])
    split=pd.read_parquet(primary_folder/'split_rows.parquet')
    pd.testing.assert_frame_equal(data.loc[train,trainer.base.KEYS].reset_index(drop=True),
        split.loc[split.role.eq('train'),trainer.base.KEYS].reset_index(drop=True),check_exact=True)
    pd.testing.assert_frame_equal(data.loc[test,trainer.base.KEYS].reset_index(drop=True),
        split.loc[split.role.eq('outer_test'),trainer.base.KEYS].reset_index(drop=True),check_exact=True)
    np.testing.assert_array_equal(weights,np.load(primary_folder/'train_weights.npy'))
    identity={'target':setting['target'],'spec':setting['spec'],'features':setting['features'],
        'outer_year':year,'scope':setting['scope'],'season':setting['season'],
        'n_train':int(train.sum()),'n_test':int(test.sum()),
        'train_rows_sha256':row_hash(data.loc[train,'source_row']),
        'test_rows_sha256':row_hash(data.loc[test,'source_row']),
        'weights_sha256':hashlib.sha256(weights.tobytes()).hexdigest(),
        'parameters':trainer.params(choice,seed),'rounds':choice['rounds'],'seed':seed}
    return digest(identity),identity

def make_plan(data,contexts,protocol):
    main_complete=trainer.OUT/'complete.json'
    main=json.loads(main_complete.read_text(encoding='utf-8'))
    assert main['status']=='complete' and main['signature']==protocol['primary_protocol_signature']
    by_context={s['context']:s for s in contexts}
    tasks=[];fits={}
    def add(family,setting,ref,seed,label):
        choice=deepcopy(ref['choice']);fit_id,identity=fitting_identity(data,setting,ref['year'],choice,seed,ref)
        folder=OUT/'models'/str(ref['year'])/fit_id
        if fit_id not in fits:
            fits[fit_id]={'fit_id':fit_id,'setting':setting,'year':ref['year'],
                'choice':choice,'seed':seed,'folder':str(folder),'identity':identity}
        # Store each scientific route even when its physical fit is shared.
        tasks.append({'family':family,'context':setting['context'],'reference_context':ref['context'],
            'target':setting['target'],'spec':setting['spec'],'year':ref['year'],
            'seed':seed,'route':label,'fit_id':fit_id,'reference':ref,'requested_choice':choice})
    physics=[s for s in contexts if s['information_set']=='physics47']
    assert len(physics)==3
    for enhanced in physics:
        reduced=deepcopy(by_context[enhanced['context'].replace('__physics47','__shared39')])
        assert len(enhanced['features'])-len(reduced['features'])==8
        for year in trainer.YEARS:add('physics_minus8',reduced,reference(enhanced,year,'selected'),trainer.SEED,'matched_minus8')
    full=by_context['CPM__chemical_plus_O3'];reduced=deepcopy(by_context['CPM__chemical_controls'])
    assert set(full['features'])-set(reduced['features'])=={'CO3'}
    for year in trainer.YEARS:add('chemical_minus_O3',reduced,reference(full,year,'selected'),trainer.SEED,'matched_without_O3')
    shared=[s for s in contexts if s['information_set']=='shared39' and s['scope']=='global']
    assert len(shared)==3
    for setting in shared:
        for year in trainer.YEARS:
            for route in ['selected','uniform']:
                ref=reference(setting,year,route)
                for seed in SEEDS:add('seed_replay',deepcopy(setting),ref,seed,route)
    assert len(tasks)==112 and len(fits)<=112
    body={'protocol_signature':protocol['signature'],'main_complete_sha256':trainer.base.sha(main_complete),
        'requested_routes':len(tasks),'distinct_fit_configurations':len(fits),'tasks':tasks,'fits':fits}
    body['signature']=digest(body)
    path=OUT/'frozen_plan.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==body,'Primary selection or supplementary plan changed'
    else:trainer.save(path,body)
    return body

def paired_frame(first,second):
    keys=trainer.base.KEYS
    a=first.sort_values('source_row').reset_index(drop=True)
    b=second.sort_values('source_row').reset_index(drop=True)
    check=[*keys,'custom_year','get_season','network_epoch','CPM','CO3']
    pd.testing.assert_frame_equal(a[check],b[check],check_exact=True)
    out=a[check].copy();out['reference_prediction']=a.prediction.to_numpy()
    out['new_prediction']=b.prediction.to_numpy()
    assert np.isfinite(out[['reference_prediction','new_prediction']].to_numpy()).all()
    return out

def assemble(plan,fit_seals,protocol):
    index=[];groups=defaultdict(list);taskmap={}
    def write_pair(frame,family,context,route,seed,year,target,spec,meta):
        path=OUT/'paired_OOF'/family/context/route/f'seed_{seed}'/f'{year}.parquet'
        path.parent.mkdir(parents=True,exist_ok=True);frame.to_parquet(path,index=False)
        record={'family':family,'context':context,'route':route,'seed':seed,'outer_year':year,
            'target':target,'spec':spec,'n':len(frame),'path':str(path),'sha256':trainer.base.sha(path),**meta}
        index.append(record);groups[(family,context,route,seed,target,spec)].append(path)
    for task in plan['tasks']:
        fit=plan['fits'][task['fit_id']]
        control=pd.read_parquet(Path(fit['folder'])/'predictions.parquet')
        original=pd.read_parquet(Path(task['reference']['model_folder'])/'predictions.parquet')
        if task['family']=='seed_replay':pair=paired_frame(original,control)
        else:pair=paired_frame(control,original)
        write_pair(pair,task['family'],task['reference_context'],task['route'],task['seed'],
            task['year'],task['target'],task['spec'],{'fit_id':task['fit_id'],
            'primary_selection_sha256':task['reference']['selection_sha256']})
        if task['family']=='seed_replay':taskmap[(task['context'],task['year'],task['route'],task['seed'])]=task
        del pair,control,original
    for context in sorted({k[0] for k in taskmap}):
        for year in trainer.YEARS:
            for seed in SEEDS:
                chosen=taskmap[(context,year,'selected',seed)];uniform=taskmap[(context,year,'uniform',seed)]
                a=pd.read_parquet(Path(plan['fits'][uniform['fit_id']]['folder'])/'predictions.parquet')
                b=pd.read_parquet(Path(plan['fits'][chosen['fit_id']]['folder'])/'predictions.parquet')
                pair=paired_frame(a,b)
                write_pair(pair,'seed_selected_vs_uniform',context,'selected_vs_uniform',seed,year,
                    chosen['target'],chosen['spec'],{'selected_fit_id':chosen['fit_id'],'uniform_fit_id':uniform['fit_id']})
                del pair,a,b
    metrics=[]
    for key,paths in groups.items():
        family,context,route,seed,target,spec=key
        frame=pd.concat([pd.read_parquet(path) for path in paths],ignore_index=True)
        assert frame.source_row.is_unique
        subsets=[('all','all',frame),*[('season',str(v),p) for v,p in frame.groupby('get_season')],
            *[('year',str(v),p) for v,p in frame.groupby('custom_year')]]
        for scope,label,part in subsets:
            ref=trainer.base.metrics(part[target],part.reference_prediction)
            new=trainer.base.metrics(part[target],part.new_prediction)
            metrics.append({'family':family,'context':context,'route':route,'seed':seed,'target':target,'spec':spec,
                'scope':scope,'group':label,'n':len(part),
                **{'reference_'+k:v for k,v in ref.items() if k!='n'},
                **{'new_'+k:v for k,v in new.items() if k!='n'},
                'RMSE_gain_reference_minus_new':ref['RMSE']-new['RMSE'],
                'MAE_gain_reference_minus_new':ref['MAE']-new['MAE'],
                'absolute_bias_improvement':abs(ref['bias'])-abs(new['bias'])})
        del frame;gc.collect()
    trainer.csv(pd.DataFrame(index),OUT/'paired_OOF_index.csv')
    trainer.csv(pd.DataFrame(metrics),OUT/'matched_controls_metrics.csv')
    trainer.save(OUT/'complete.json',{'status':'complete','protocol_signature':protocol['signature'],
        'frozen_plan_signature':plan['signature'],'requested_model_routes':len(plan['tasks']),
        'distinct_fitted_models':len(fit_seals),'paired_OOF_partitions':len(index),
        'extra_seed_reselection':False,'metrics_sha256':trainer.base.sha(OUT/'matched_controls_metrics.csv'),
        'paired_index_sha256':trainer.base.sha(OUT/'paired_OOF_index.csv')})

def main(run=False,plan_only=False):
    protocol=frozen_protocol()
    if not (run or plan_only):
        print('SECONDARY_PROTOCOL_FROZEN; no model fitting or new OOF performance read',flush=True);return
    # Completion gate is checked before reading settings or touching the GPU.
    complete=trainer.OUT/'complete.json'
    assert complete.exists(),'Complete primary v2 training before supplementary controls'
    data,x,contexts=trainer.prepare()
    assert trainer.base.sha(trainer.base.SOURCE)==protocol['source_sha256']
    assert trainer.base.sha(trainer.PHYS)==protocol['physics_features_sha256']
    plan=make_plan(data,contexts,protocol)
    if plan_only:
        print('SECONDARY_PLAN_FROZEN',len(plan['tasks']),len(plan['fits']),'no fitting',flush=True);return
    seals={}
    for count,(fit_id,fit) in enumerate(plan['fits'].items(),1):
        seals[fit_id]=trainer.fit_outer(data,x,fit['setting'],fit['year'],fit['choice'],
            Path(fit['folder']),protocol['signature'],seed=fit['seed'])
        trainer.save(OUT/'progress.json',{'stage':'fitting','completed_distinct_models':count,
            'total_distinct_models':len(plan['fits']),'requested_routes':len(plan['tasks'])})
    assemble(plan,seals,protocol)
    print('SECONDARY_CONTROLS_COMPLETE',len(seals),'distinct models',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args();assert not(args.run and args.plan_only)
    main(args.run,args.plan_only)
