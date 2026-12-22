"""Refit and explain XGBoost across four retrospective Changsha pollution contexts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from model_changsha_pm25_ozone import (
    ROOT, SOURCE, TEST_START, design_matrix, error_metrics, json, load_records, np, pd, xgb,
)


OUT = ROOT / 'outputs/changsha_four_states_threshold_20261130/stratified'
KEYS = ['source_excel_row', 'Site', 'Date']
FIELDS = ['Day_RH', 'Day_SSR']
GROUP = ['Site', 'get_season']
YEARS = (2019, 2020, 2021, 2022)
DEPTHS = (2, 3)
STEPS = (140, 250, 400)
SEED = 20261130


def periods(t, cutoff):
    return t.Date.lt(cutoff).to_numpy(), t.Date.ge(cutoff).to_numpy()


def contexts(t, training):
    numerical = t.loc[training].groupby(GROUP)[['VC10', 'CPM']].median()
    linked = numerical.reindex(pd.MultiIndex.from_frame(t[GROUP])).to_numpy()
    assert np.isfinite(linked).all()
    dispersion = t.VC10.to_numpy() < linked[:, 0]
    concentration = t.CPM.to_numpy() <= linked[:, 1]
    return 1 + 2*dispersion.astype(int) + concentration.astype(int)


def params(depth):
    return dict(objective='reg:squarederror', tree_method='hist', max_depth=depth, eta=.045,
                min_child_weight=20, max_bin=96, reg_lambda=12., nthread=2, seed=SEED)


def matrix(x, y=None, weights=None):
    return xgb.DMatrix(x, label=y, weight=weights, nthread=2)


def native_shap(model, dataset, predictors, device):
    model.set_param({'device': device, 'nthread':2})
    value = model.predict(dataset, pred_contribs=True)
    estimate = model.predict(dataset)
    np.testing.assert_allclose(value.astype(float).sum(axis=1), estimate, rtol=2e-5, atol=.003)
    selected = [predictors.index(field) for field in FIELDS]
    return estimate, value[:,selected], float(np.max(np.abs(value.sum(axis=1,dtype=float)-estimate)))


def search_fold(data, x, year):
    cutoff = pd.Timestamp(year, 3, 1)
    train, valid = periods(data, cutoff)
    valid = valid & data.Date.lt(pd.Timestamp(year+1, 3, 1)).to_numpy()
    label = contexts(data, train)
    rows = []
    for state in range(1,5):
        fit = train & (label==state)
        test = valid & (label==state)
        dtrain = matrix(x.loc[fit], data.CPM[fit])
        dtest = matrix(x.loc[test])
        for depth in DEPTHS:
            fitted = xgb.train(params(depth), dtrain, num_boost_round=max(STEPS))
            for step in STEPS:
                values = fitted.predict(dtest, iteration_range=(0,step))
                rows.append(dict(year=year, state=state, depth=depth, rounds=step,
                                 **error_metrics(data.CPM[test].to_numpy(), values)))
    return rows


def point_fit(data, x, training, validation, label, chosen, device, keep_models=False):
    table = data.loc[validation,[*KEYS,'custom_year','get_season','CPM','CO3',*FIELDS]].copy()
    table['state'] = label[validation]
    table[['prediction','RH_shap','SSR_shap']] = np.nan
    audit = []
    for s, sel in chosen.iterrows():
        fit = training & (label==s)
        test = validation & (label==s)
        dm = matrix(x.loc[test])
        model = xgb.train(params(int(sel.depth)), matrix(x.loc[fit],data.CPM[fit]), num_boost_round=int(sel.rounds))
        values, shap, error = native_shap(model, dm, list(x.columns), device)
        table.loc[test[validation],['prediction','RH_shap','SSR_shap']] = np.column_stack([values,shap])
        audit.append(dict(state=s, additivity_error=error, train_n=int(fit.sum()),
                          **error_metrics(data.CPM[test].to_numpy(), values)))
        if keep_models:
            path = OUT / f'context_{s}.ubj'
            model.save_model(path)
            replay = xgb.Booster()
            replay.load_model(path)
            replay.set_param({'device':device,'nthread':2})
            np.testing.assert_array_equal(values, replay.predict(dm))
    assert table[['RH_shap','SSR_shap']].notna().all().all()
    return table, audit


def blocks(t, size=14):
    seasons = {'春季':3,'夏季':6,'秋季':9,'冬季':12}
    month = t.get_season.map(seasons)
    start = pd.to_datetime(dict(year=t.custom_year,month=month,day=1))
    b = ((t.Date-start).dt.days//size).to_numpy()
    keyed = pd.DataFrame(dict(group=t.custom_year.astype(str)+'_'+t.get_season, block=b, row=np.arange(len(t))))
    return [[chunk.row.to_numpy() for _,chunk in group.groupby('block')] for _,group in keyed.groupby('group')]


def sample_weights(strata, rows, rng):
    picked = np.concatenate([part[i] for part in strata for i in rng.integers(len(part), size=len(part))])
    weight = np.bincount(picked,minlength=rows).astype('int16')
    assert len(weight)==rows
    return weight


def bootstrap(data, x, train, test, label, chosen, device, repeats):
    tr = data.loc[train].reset_index(drop=True)
    te = data.loc[test].reset_index(drop=True)
    tm = x.loc[train].reset_index(drop=True)
    vm = x.loc[test].reset_index(drop=True)
    # Keep the training/validation calendar blocks independent and resample every matched day as one unit.
    train_blocks, test_blocks = blocks(tr),blocks(te)
    masks = {s: (label[train]==s,label[test]==s) for s in chosen.index}
    evaluation = {s:matrix(vm.loc[test_s]) for s,(_,test_s) in masks.items()}
    adjustments = np.empty((repeats,len(te),2),dtype='float32')
    test_weights = np.empty((repeats,len(te)),dtype='int16')

    def draw(sim):
        train_w = sample_weights(train_blocks,len(tr),np.random.default_rng(SEED+sim))
        test_w = sample_weights(test_blocks,len(te),np.random.default_rng(SEED+3000+sim))
        results = np.empty((len(te),2),dtype='float32')
        for s,sel in chosen.iterrows():
            tr_s,te_s = masks[s]
            good = tr_s & (train_w>0)
            design = matrix(tm.loc[good],tr.CPM[good],train_w[good].astype('float32'))
            m = xgb.train(params(int(sel.depth)),design,num_boost_round=int(sel.rounds))
            _,phi,_ = native_shap(m,evaluation[s],list(x.columns),device)
            results[te_s] = phi
        return sim,results,test_w

    # A future per replicate owns every model used in its resample.
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(draw,i) for i in range(repeats)]
        for completed,job in enumerate(as_completed(jobs),start=1):
            sim,phi,weights = job.result()
            adjustments[sim] = phi
            test_weights[sim] = weights
            if completed%10==0 or completed==repeats:
                print(f'四情景日期块重训 {completed}/{repeats}',flush=True)
    assert np.isfinite(adjustments).all()
    np.savez_compressed(OUT/'block_refits.npz',phi=adjustments, weights=test_weights,
                       source_excel_row=te.source_excel_row.to_numpy(), state=label[test])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--repeats',type=int,default=100)
    cli=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data=load_records(SOURCE)
    data['VC10']=data.Wind_speed*data.Day_BLH
    predictors,design,_=design_matrix(data)
    x=predictors[design['weather_o3']]
    assert {'CPM','VC10','state'}.isdisjoint(x)
    train,test=periods(data,TEST_START)
    state=contexts(data,train)
    archived=pd.read_csv(ROOT/'outputs/changsha_four_states_20261120/全部站点日四情景.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(data[KEYS],archived[KEYS],check_exact=True)
    np.testing.assert_array_equal(state,archived.state)
    (OUT/'protocol.json').write_text(json.dumps(dict(early_years=YEARS, cut=str(TEST_START.date()),
         features=x.columns.tolist(), target='CPM', status='observed PM groups are retrospective only',
         grid=dict(depth=DEPTHS, rounds=STEPS), settings=params(2), replicates=cli.repeats, block_days=14,
         source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    # Probe the SHAP runtime before dispatching the full experiment.
    subset=x.iloc[:100]
    dm=matrix(subset,data.CPM.iloc[:100])
    native_shap(xgb.train(params(2),dm,num_boost_round=10),dm,list(x.columns),cli.device)
    with ThreadPoolExecutor(max_workers=3) as pool:
        runs=list(pool.map(lambda y:search_fold(data,x,y),YEARS))
    search=pd.DataFrame([row for group in runs for row in group])
    ranked=search.groupby(['state','depth','rounds'],as_index=False).RMSE.mean()
    frozen=ranked.sort_values(['RMSE','depth','rounds']).drop_duplicates('state').set_index('state').sort_index()
    search.to_csv(OUT/'逐年选参.csv',index=False,encoding='utf-8-sig')
    frozen.reset_index().to_csv(OUT/'冻结参数.csv',index=False,encoding='utf-8-sig')
    early=[]
    for year in YEARS:
        a,z=periods(data,pd.Timestamp(year,3,1))
        z = z & data.Date.lt(pd.Timestamp(year+1,3,1)).to_numpy()
        early_frame,_=point_fit(data,x,a,z,contexts(data,a),frozen,cli.device)
        early.append(early_frame.assign(explanation_year=year))
    pd.concat(early).to_csv(OUT/'逐年验证SHAP.csv',index=False,encoding='utf-8-sig')
    point, metrics=point_fit(data,x,train,test,state,frozen,cli.device,keep_models=True)
    point.to_csv(OUT/'留出期逐站SHAP.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(metrics).to_csv(OUT/'按情景拟合验证.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(metrics).round(4).to_string(index=False),flush=True)
    if cli.repeats:
        bootstrap(data,x,train,test,state,frozen,cli.device,cli.repeats)


if __name__=='__main__':
    main()
