"""Fit final all-label historical models after buffered-month validation."""
from pathlib import Path
import sys,json,time,gc,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
import beijing_blocked_interpolation_v3 as design
import numpy as np
import pandas as pd
import xgboost as xgb

OUT=ROOT/'outputs/beijing_optimization_20261117/historical_full_models'
BOOT=ROOT/'outputs/beijing_optimization_20261117/retrospective_bootstrap/baseline'

def run():
    assert (design.OUT/'complete.json').exists()
    OUT.mkdir(parents=True,exist_ok=True);data,x,contexts,_,_=design.prepare();index=[]
    for s in contexts:
        selection_path=design.OUT/'full_selection'/s['context']/'full_fit_selection.json'
        selection=json.loads(selection_path.read_text(encoding='utf-8'))
        assert selection['source_sha256']==design.BASE.sha(design.BASE.SOURCE)
        assert selection['parent_protocol_sha256']==design.BASE.sha(design.OUT/'protocol.json')
        # The same all-data conditional model is genuinely fitted and retained
        # as the audited bootstrap baseline; reuse that model once available.
        if s['context']=='CPM__conditional_O3__shared39':
            if not (BOOT/'complete.json').exists():continue
            seal=json.loads((BOOT/'complete.json').read_text(encoding='utf-8'))
            boot_protocol=json.loads((BOOT.parent/'protocol.json').read_text(encoding='utf-8'))
            assert boot_protocol['origin_selection_sha256']==design.BASE.sha(selection_path)
            assert boot_protocol['parent_model_protocol_sha256']==selection['parent_protocol_sha256']
            assert boot_protocol['choice']==selection['choice']
            assert boot_protocol['parameters']==selection['parameters']
            assert boot_protocol['features']==s['features'] and boot_protocol['groups']==s['groups']
            assert seal['signature']==boot_protocol['signature']
            assert seal['reference_rows']==115891 and seal['fit_seed']==selection['choice']['seed']
            assert seal['policy']==selection['choice']['policy']
            for name,digest in seal['sha256'].items():assert design.BASE.sha(BOOT/name)==digest
            model_path=BOOT/'full_model.ubj'
            assert design.BASE.sha(model_path)==seal['sha256']['full_model.ubj']
            assert seal['rounds']==selection['choice']['rounds']
            index.append({'context':s['context'],'target':s['target'],'n_train':115891,'model_path':str(model_path),
                'selection_path':str(selection_path),'selection_sha256':design.BASE.sha(selection_path),
                'model_sha256':design.BASE.sha(model_path),'origin':'exact same selected-model full-data bootstrap baseline'})
            continue
        folder=OUT/s['context'];folder.mkdir(exist_ok=True);complete=folder/'complete.json'
        identity={'selection_sha256':design.BASE.sha(selection_path),'source_sha256':selection['source_sha256'],
            'parent_protocol_sha256':selection['parent_protocol_sha256'],'producer_sha256':design.BASE.sha(__file__)}
        if complete.exists():
            old=json.loads(complete.read_text(encoding='utf-8'));assert old['identity']==identity
            for name,digest in old['files'].items():assert design.BASE.sha(folder/name)==digest
            index.append(old);continue
        mask=design.eligible(data,s);started=time.perf_counter();weights=np.ones(int(mask.sum()))
        with design.gpu_lock():
            matrix=xgb.DMatrix(x.loc[mask,s['features']],label=data.loc[mask,s['target']],weight=weights,nthread=4)
            b=xgb.train(selection['parameters'],matrix,num_boost_round=selection['choice']['rounds'])
            fitted=b.predict(matrix)
        assert b.num_boosted_rounds()==selection['choice']['rounds'] and b.feature_names==s['features']
        b.save_model(folder/'model.ubj')
        rows=data.loc[mask,design.BASE.KEYS].copy();rows['training_weight']=1.;rows.to_parquet(folder/'training_rows.parquet',index=False)
        np.save(folder/'training_predictions_for_QA_only.npy',fitted)
        record={'identity':identity,'context':s['context'],'target':s['target'],'task':design.TASK,
            'n_train':int(mask.sum()),'features':s['features'],'groups':s['groups'],'choice':selection['choice'],
            'model_path':str(folder/'model.ubj'),'selection_path':str(selection_path),
            'fit_seconds':time.perf_counter()-started,'fit_scope':'all eligible original study-period labels, no validation rows removed in final full fit',
            'training_row_sha256':hashlib.sha256(rows.source_row.to_numpy(dtype=np.int64).tobytes()).hexdigest(),
            'reported_performance_source':'buffered held-month OOF, not these in-sample training predictions',
            'files':{p.name:design.BASE.sha(p) for p in [folder/'model.ubj',folder/'training_rows.parquet',folder/'training_predictions_for_QA_only.npy']}}
        design.save(complete,record);index.append(record)
        print('FULL_MODEL',s['context'],int(mask.sum()),selection['choice']['rounds'],flush=True)
        del b,matrix;gc.collect()
    design.save(OUT/'model_index.json',index)
    design.save(OUT/'complete.json',{'status':'complete' if len(index)==9 else 'awaiting_conditional_bootstrap_baseline',
        'n_contexts_completed':len(index),'parent_model_protocol_sha256':design.BASE.sha(design.OUT/'protocol.json'),
        'complete_eligible_original_data_retained':True,'models':index})

if __name__=='__main__':run()
