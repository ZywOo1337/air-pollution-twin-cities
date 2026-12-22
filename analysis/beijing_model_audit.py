"""Independent source-key and native-prediction audit of completed Beijing folds."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import beijing_model_training as experiment


def audit(folder,data,x,setting):
    folder=Path(folder)
    seal=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
    for file,hashvalue in seal['artifact_sha256'].items():
        assert experiment.sha(folder/file)==hashvalue
    meta=json.loads((folder/'selection.json').read_text(encoding='utf-8'))
    saved=pd.read_parquet(folder/'OOF_predictions.parquet')
    train,test=experiment.split_masks(data,setting,meta['outer_year'])
    expected=data.loc[test,experiment.KEYS].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected,saved[experiment.KEYS],check_dtype=False)
    assert not saved.duplicated(['Date','Site']).any()
    assert data.loc[train,'Date'].max()<saved.Date.min()
    maximum_replay=maximum_shap=maximum_linear=0.
    for key,d in meta['models'].items():
        descriptor,booster,linear=experiment.load_outer_model(folder,key)
        use=saved.source_row.iloc[np.linspace(0,len(saved)-1,min(96,len(saved)),dtype=int)].to_numpy()
        xx=x.loc[use]
        predicted=experiment.route_predict(booster,linear,xx,descriptor)
        reconstructed=np.zeros(len(xx),dtype=float)
        if booster is not None:
            assert booster.feature_names==descriptor['tree_features']
            assert booster.num_boosted_rounds()==d['choice']['rounds']
            dm=experiment.xgb.DMatrix(xx[descriptor['tree_features']],nthread=1)
            c=booster.predict(dm,pred_contribs=True,approx_contribs=False).astype(float)
            tree=booster.predict(dm).astype(float)
            maximum_shap=max(maximum_shap,float(np.max(np.abs(c.sum(axis=1)-tree))))
            reconstructed+=c.sum(axis=1)
        if linear is not None:
            contrib,bias=experiment.linear_attribution(linear,xx)
            line=experiment.linear_predict(linear,xx)
            maximum_linear=max(maximum_linear,float(np.max(np.abs(contrib.sum(axis=1)+bias-line))))
            reconstructed+=contrib.sum(axis=1)+bias
        assert np.max(np.abs(reconstructed-predicted))<.01
        for col in saved:
            if col.startswith('model_'):
                local=saved.set_index('source_row').loc[use]
                mask=local[col].eq(key).to_numpy()
                if mask.any():
                    targetcol='pred_'+col[6:]
                    maximum_replay=max(maximum_replay,float(np.max(np.abs(predicted[mask]-local.loc[mask,targetcol].to_numpy()))))
        del booster,linear
    assert maximum_replay<1e-7
    assert maximum_shap<.01 and maximum_linear<1e-7
    return {'target':setting['target'],'spec':setting['spec'],'year':meta['outer_year'],
       'source_key_count':len(saved),'n_train':int(train.sum()),'native_model_count':len(meta['models']),
       'maximum_saved_prediction_replay_error':maximum_replay,
       'maximum_native_SHAP_additivity_error':maximum_shap,'maximum_linear_additivity_error':maximum_linear,
       'source_keys_exact':True,'no_temporal_overlap':True,'all_artifact_hashes_valid':True}


def run():
    data,x,settings=experiment.prepare();reports=[]
    for s in settings:
        for year in experiment.YEARS:
            folder=experiment.OUT/'outer'/str(year)/experiment.config_key(s)
            if (folder/'complete.json').exists():reports.append(audit(folder,data,x,s))
    experiment.save_json(experiment.OUT/'native_replay_audit.json',{'folds_checked':len(reports),'results':reports})
    print(json.dumps({'folds_checked':len(reports),'max_replay_error':max([r['maximum_saved_prediction_replay_error'] for r in reports],default=0.),'max_SHAP_error':max([r['maximum_native_SHAP_additivity_error'] for r in reports],default=0.)},indent=2))


if __name__=='__main__':run()
