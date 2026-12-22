"""Fixed-parameter refits of the Changsha gases+weather+O3 model, block sampled by date."""
from changsha_factor_switch_boot import blocks, sample, MET
from model_changsha_pm25_ozone import ROOT,OUT,SOURCE,TEST_START,load_records,design_matrix,np,pd,xgb
import json

DEST=ROOT/'outputs/changsha_new_thresholds_20261120/pairs'
FACTORS=MET+['O₃','CO','NO₂','SO₂']
if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    data=load_records(SOURCE)
    x,spec,groups=design_matrix(data)
    columns=spec['gases_o3']
    train=data.Date<TEST_START
    xt=x.loc[train,columns].reset_index(drop=True)
    yt=data.loc[train,'CPM'].to_numpy()
    ev=xgb.DMatrix(x.loc[~train,columns],nthread=4)
    tr=blocks(data[train].reset_index(drop=True));te=blocks(data[~train].reset_index(drop=True))
    meta=json.loads((OUT/'建模元数据.json').read_text('utf8'))['models']['gases_o3']
    m=xgb.Booster();m.load_model(OUT/'模型/gases_o3.ubj')
    def group(model):
        model.set_param({'device':'cuda:0','nthread':4})
        s=model.predict(ev,pred_contribs=True)
        return np.column_stack([s[:,[columns.index(c) for c in groups[f]]].sum(1) for f in FACTORS])
    original=pd.read_csv(OUT/'测试集_SHAP_gases_o3.csv')
    np.testing.assert_allclose(group(m),original[FACTORS],atol=.003)
    sh=[];weights=[]
    for i in range(100):
        idx=sample(tr,42000+i)
        m=xgb.train(meta['parameters'],xgb.DMatrix(xt.iloc[idx],label=yt[idx],nthread=4),num_boost_round=meta['selection']['rounds'])
        sh.append(group(m));weights.append(np.bincount(sample(te,93000+i),minlength=ev.num_row()).astype('int16'))
        if (i+1)%20==0:print('completed',i+1,flush=True)
    np.savez(DEST/'gas_refits.npz',sh=sh,weights=weights,features=FACTORS)
