"""Keep all physical and pollutant attributions from the 100 gas-model refits."""
from changsha_factor_switch_boot import (ROOT, OUT, SOURCE, TEST_START, load_records, blocks, sample,
                                         design_matrix, MET, json, np, xgb)

dest=ROOT/'outputs/changsha_new_thresholds_20261120/gas_model_refits.npz'
data=load_records(SOURCE)
x,specs,groups=design_matrix(data)
cols=specs['gases_o3'];names=MET+['O₃','CO','NO₂','SO₂']
train=data.Date<TEST_START
xt=x.loc[train,cols].reset_index(drop=True);y=data.CPM[train].to_numpy()
test=xgb.DMatrix(x.loc[~train,cols],nthread=4)
tr=blocks(data[train].reset_index(drop=True));te=blocks(data[~train].reset_index(drop=True))
meta=json.loads((OUT/'建模元数据.json').read_text('utf8'))['models']['gases_o3']
sh=[];w=[]
if dest.exists():
    with np.load(dest) as z:sh=list(z['sh']);w=list(z['weights'])
for i in range(len(sh),100):
    ix=sample(tr,42000+i)
    model=xgb.train(meta['parameters'],xgb.DMatrix(xt.iloc[ix],label=y[ix],nthread=4),
                    num_boost_round=meta['selection']['rounds'])
    model.set_param({'device':'cuda:0'})
    v=model.predict(test,pred_contribs=True)
    sh.append(np.column_stack([v[:,[cols.index(c) for c in groups[f]]].sum(axis=1) for f in names]))
    w.append(np.bincount(sample(te,93000+i),minlength=test.num_row()).astype('int16'))
    if (i+1)%10==0:
        tmp=dest.with_suffix('.tmp.npz');np.savez(tmp,sh=sh,weights=w,features=names);tmp.replace(dest)
        print('gas refits',i+1,flush=True)
