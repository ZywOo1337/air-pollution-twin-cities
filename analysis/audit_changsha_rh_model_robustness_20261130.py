"""Re-fit the fixed state-2 RH sign check with feature and grouping alternatives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

from fit_changsha_four_context_threshold import (
    KEYS, OUT as STRATIFIED, SEED, YEARS, blocks, contexts, native_shap, params, sample_weights,
)
from model_changsha_pm25_ozone import (
    OUT as POOLED, ROOT, SOURCE, TEST_START, design_matrix, error_metrics, load_records, np, pd, write_csv, xgb,
)
from review_changsha_context_crossings import crossings
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HOME = STRATIFIED.parent
OUT = HOME / 'followup/model_robustness'
CALENDAR = {'doy_sin', 'doy_cos', 'elapsed_years'}
FEATURE = '相对湿度'
FITTED = ('分组基线', '加入共污染物', '移除日历特征', '移除站点特征', '气象K-means分组')


def alternative_labels(data, train):
    keys = ['Site', 'get_season']
    design = data[keys].assign(log_wind=np.log1p(data.Wind_speed), log_blh=np.log1p(data.Day_BLH))
    fields = ['log_wind', 'log_blh']
    train_median = design.loc[train].groupby(keys)[fields].median()
    centered = design[fields].to_numpy() - train_median.reindex(pd.MultiIndex.from_frame(design[keys])).to_numpy()
    with threadpool_limits(limits=2):
        scaled = StandardScaler().fit(centered[train]).transform(centered)
        cluster = KMeans(n_clusters=2, n_init=30, random_state=SEED).fit(scaled[train]).predict(scaled)
    train_vc = data.loc[train, 'VC10'].groupby(cluster[train]).median()
    pm_median = data.loc[train].groupby(keys).CPM.median()
    high = data.CPM.to_numpy() > pm_median.reindex(pd.MultiIndex.from_frame(data[keys])).to_numpy()
    return 1 + 2*(cluster!=train_vc.idxmax()).astype(int) + (~high).astype(int)


def xgb_matrix(rows, weights=None):
    x, y = rows
    return xgb.DMatrix(x, label=y, nthread=2, weight=weights)


def fit(train, test, names, depth, rounds, train_weight=None):
    evaluation_matrix = xgb_matrix(test)
    trained = xgb.train(params(depth), xgb_matrix(train, train_weight), num_boost_round=rounds)
    pred, phi, residual = native_shap(trained, evaluation_matrix, names, 'cuda')
    return pred, phi[:, 0], residual


def intervals(values):
    finite = values[np.isfinite(values)]
    if len(finite)<.9*len(values):
        return np.nan, np.nan
    return tuple(np.quantile(finite,[.025,.975]))


def weighted_average(value, weights):
    weight_total = weights.sum(axis=1)
    return np.divide((value*weights).sum(axis=1), weight_total,
                     out=np.full(len(weights),np.nan), where=weight_total>0)


def refit(x, data, fitting, testing, train_w, test_w, fields, depth, rounds):
    train_x = x.loc[fitting, fields].reset_index(drop=True)
    train_y = data.CPM[fitting].to_numpy()
    eval_x = x.loc[testing, fields]
    eval_y = data.CPM[testing].to_numpy()
    eval_matrix = xgb_matrix((eval_x, eval_y))
    draws = train_w[:, fitting[data.Date.lt(TEST_START).to_numpy()]]

    def one_boot(weights):
        positive = weights>0
        train_matrix = xgb_matrix((train_x.loc[positive],train_y[positive]), weights[positive].astype('float32'))
        trained = xgb.train(params(depth),train_matrix,num_boost_round=rounds)
        _,phi,_ = native_shap(trained,eval_matrix,fields,'cuda')
        return phi[:,0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        re_fit = np.array(list(pool.map(one_boot,draws)))
    weights = test_w[:,testing[data.Date.ge(TEST_START).to_numpy()]]
    return re_fit, weights


def signed_bands(rows, values, draws, weights, limits, label, sample, phase, interval_type):
    stats = []
    rho = rows.Day_RH.to_numpy()
    for side, (lo,hi) in limits.items():
        use = (rho>=lo)&(rho<=hi)
        low_ci,hi_ci = intervals(weighted_average(draws[:,use],weights[:,use]))
        stats.append(dict(model=label, sample=sample, phase=phase, interval_type=interval_type, side=side,
                          RH_min=lo, RH_max=hi, n_records=int(use.sum()), n_dates=rows.Date[use].nunique(),
                          mean_SHAP=values[use].mean() if use.any() else np.nan, lower95=low_ci, upper95=hi_ci))
    return stats


def root_check(rows, values, draws, weights, mn, mx, anchor, label, sample, interval_type):
    centers = np.arange(.025,1,.05)
    u = (rows.Day_RH.to_numpy()-mn)/(mx-mn)
    grid = np.linspace(0.,1.,21)
    val_matrix = np.full((len(draws),20), np.nan)
    aggregate = np.full(20,np.nan)
    curves = []
    for i, center in enumerate(centers):
        pick = (u>=grid[i]) & (u<grid[i+1] if i<19 else u<=grid[i+1])
        n_dates = rows.Date[pick].nunique()
        if pick.sum()>=30 and n_dates>=10:
            aggregate[i] = values[pick].mean()
            val_matrix[:,i] = weighted_average(draws[:,pick],weights[:,pick])
        lo,hi = intervals(val_matrix[:,i])
        curves.append(dict(model=label,sample=sample,z=center,RH_pct=mn+center*(mx-mn),
                           mean_SHAP=aggregate[i],lo95=lo,hi95=hi,n_rows=int(pick.sum()),n_dates=n_dates))

    def nearby(series):
        candidates = [z for z,direction,_ in crossings(centers,series)
                      if direction<0 and abs(z-anchor)<=.10]
        return min(candidates,key=lambda z:abs(z-anchor)) if candidates else np.nan

    root=nearby(aggregate)
    hits=np.asarray([nearby(series) for series in val_matrix])
    finite=hits[np.isfinite(hits)]
    lo,hi = np.quantile(finite,[.025,.975]) if len(finite)>=10 else (np.nan,np.nan)
    return dict(model=label,sample=sample,interval_type=interval_type,point_RH=mn+(mx-mn)*root,
                n_found=len(finite), draws=len(hits), conditional_RH_lo=mn+(mx-mn)*lo,
                conditional_RH_hi=mn+(mx-mn)*hi),curves


def humidity_quality_check(data, te_set, train, standard, point_base, draws, weights, limits, mn, mx, anchor):
    conditions = [('完整训练期', data.loc[train]), ('完整留出期',te_set),
                  ('情景2留出期',te_set.loc[standard[~train]])]
    counts = [dict(scope=name,records=len(frame),dates=frame.Date.nunique(),RH_max=frame.Day_RH.max(),
                   above_100=int(frame.Day_RH.gt(100.).sum()),
                   dates_above_100=frame.loc[frame.Day_RH.gt(100.),'Date'].nunique()) for name,frame in conditions]
    write_csv(pd.DataFrame(counts),OUT/'湿度大于100_记录核验.csv')
    outcomes = []
    for filter_high in (False,True):
        label = '排除留出期RH>100%' if filter_high else '原留出期'
        selected = standard[~train].copy()
        bounds = limits.copy()
        if filter_high:
            selected &= te_set.Day_RH.le(100.).to_numpy()
            bounds['右侧'] = (limits['右侧'][0],100.)
        frame = te_set.loc[selected]
        values = point_base.loc[selected,'RH_shap'].to_numpy()
        sampled, drawn_weight = draws[:,selected],weights[:,selected]
        flags = signed_bands(frame,values,sampled,drawn_weight,bounds,'分组基线',label,'留出期','日期块重训和重抽留出日期')
        root,_ = root_check(frame,values,sampled,drawn_weight,mn,mx,anchor,'分组基线',label,'日期块重训和重抽留出日期')
        for row in flags:
            outcomes.append({**row,**{f'crossing_{k}':root[k] for k in ('point_RH','n_found','conditional_RH_lo','conditional_RH_hi')}})
    write_csv(pd.DataFrame(outcomes),OUT/'湿度大于100_排除敏感性.csv')
    print(pd.DataFrame(counts).to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', action='store_true', help='Reuse completed fits and finish remaining models.')
    parser.add_argument('--humidity-quality-only', action='store_true',help='Recheck unusually high humidity in held-out rows.')
    cli = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data = load_records(SOURCE)
    data['VC10'] = data.Wind_speed*data.Day_BLH
    train = data.Date.lt(TEST_START).to_numpy()
    labels = contexts(data,train)
    labels_kmeans = alternative_labels(data,train)
    original = pd.read_csv(HOME/'四情景_逐站点日分组.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(data[KEYS], original[KEYS],check_exact=True)
    np.testing.assert_array_equal(labels,original.state)
    np.testing.assert_array_equal(labels_kmeans,original.state_kmeans)
    threshold = pd.read_csv(STRATIFIED/'各因子SHAP过零点_交叉核验.csv')
    anchor = threshold.loc[(threshold.state.eq(2))&(threshold.feature.eq('Day_RH')),'z'].item()
    mn,mx = data.loc[train,'Day_RH'].agg(['min','max']).to_numpy()
    limits = {'左侧':(mn+(anchor-.17)*(mx-mn),mn+(anchor-.05)*(mx-mn)),
              '右侧':(mn+(anchor+.05)*(mx-mn),mn+min(1.,anchor+.17)*(mx-mn))}
    settings = pd.read_csv(STRATIFIED/'冻结参数.csv').set_index('state')
    depth,rounds = int(settings.at[2,'depth']),int(settings.at[2,'rounds'])
    x,spec,_ = design_matrix(data)
    base_fields = spec['weather_o3']
    fields = {
        FITTED[0]:base_fields, FITTED[1]:spec['gases_o3'],
        FITTED[2]:[f for f in base_fields if f not in CALENDAR],
        FITTED[3]:[f for f in base_fields if not f.startswith('site_')], FITTED[4]:base_fields,
    }
    assert all('CPM' not in cols and 'Day_RH' in cols for cols in fields.values())
    model_parameters = dict(shared_depth=depth,shared_rounds=rounds,seed=SEED,block_days=14,anchor_z=anchor,
                            bands_RH_percent=limits,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                            resampling='New four alternatives refit training blocks and separately resample held-out date blocks 100x. Archived pooled contrasts only resample 2000 held-out date blocks.',
                            scope='Observed PM is only used to create the retrospective subgroup. SHAP always predicts PM original scale. Nearby roots use 20 bins and ±0.10 of fixed anchor.')
    (OUT/'protocol.json').write_text(json.dumps(model_parameters,indent=2,ensure_ascii=False),encoding='utf-8')

    tr_set,te_set = data.loc[train].reset_index(drop=True),data.loc[~train].reset_index(drop=True)
    b_tr,b_te = blocks(tr_set),blocks(te_set)
    boot_n = 100
    wt = np.asarray([sample_weights(b_tr,len(tr_set),np.random.default_rng(SEED+i)) for i in range(boot_n)])
    we = np.asarray([sample_weights(b_te,len(te_set),np.random.default_rng(SEED+3000+i)) for i in range(boot_n)])
    point_base = pd.read_csv(STRATIFIED/'留出期逐站SHAP.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(te_set[KEYS],point_base[KEYS],check_exact=True)
    with np.load(STRATIFIED/'block_refits.npz') as cache:
        np.testing.assert_array_equal(te_set.source_excel_row,cache['source_excel_row'])
        np.testing.assert_array_equal(we,cache['weights'])
        base_draws = cache['phi'][:,:,0]
    standard = labels==2
    if cli.humidity_quality_only:
        humidity_quality_check(data,te_set,train,standard,point_base,base_draws,we,limits,mn,mx,anchor)
        return

    outputs = {
        'metrics': OUT/'分组模型留出期误差.csv',
        'bands': OUT/'模型对照_固定湿度区间SHAP.csv',
        'roots': OUT/'模型对照_邻近过零统计.csv',
        'curves': OUT/'模型对照_分箱曲线.csv',
    }
    loaded = {key: pd.read_csv(path).to_dict('records') if cli.resume and path.is_file() else []
              for key,path in outputs.items()}
    metrics,band_rows,root_rows,curve_rows = [loaded[name] for name in ('metrics','bands','roots','curves')]
    complete = {row['model'] for row in metrics}
    for name in complete:
        assert all(any(row['model']==name for row in table) for table in (band_rows,root_rows,curve_rows))
    standard_eval = standard & ~train
    kmeans_eval = (labels_kmeans==2) & ~train
    old_weights = np.asarray([sample_weights(b_te,len(te_set),np.random.default_rng(SEED+7000+i))
                              for i in range(2000)])
    pools = {
       '统一模型 气象+臭氧':POOLED/'测试集_SHAP_weather_o3.csv',
       '统一模型 加入共污染物':POOLED/'测试集_SHAP_gases_o3.csv',
       '统一模型 移除日历特征':ROOT/'outputs/changsha_shap_refined_20261107/无时间特征对照/测试集_SHAP_weather_o3_no_calendar.csv',
    }
    for name, path in pools.items():
        if any(row['model']==name for row in root_rows):
            assert all(any(row['model']==name for row in table) for table in (band_rows,curve_rows))
            continue
        archived = pd.read_csv(path,parse_dates=['Date'])
        pd.testing.assert_frame_equal(te_set[KEYS],archived[KEYS],check_exact=True)
        keep = standard[~train]
        rows, values = te_set.loc[keep],archived.loc[keep,FEATURE].to_numpy()
        weights = old_weights[:,keep]
        values_repeat=np.broadcast_to(values,weights.shape)
        roots,curves = root_check(rows,values,values_repeat,weights,mn,mx,anchor,name,'固定通风分组','只重抽留出日期块')
        root_rows.append(roots)
        curve_rows.extend(curves)
        band_rows.extend(signed_bands(rows,values,values_repeat,weights,limits,name,'固定通风分组','留出期','只重抽留出日期块'))

    for name in FITTED:
        if name in complete:
            print(name, 'verified archived', flush=True)
            continue
        sample = '气象K-means分组' if name==FITTED[4] else '固定通风分组'
        categories = labels_kmeans==2 if name==FITTED[4] else standard
        testing = kmeans_eval if name==FITTED[4] else standard_eval
        fitting = categories & train
        cols = fields[name]
        use = categories[~train]
        rows = data.loc[testing]
        if name==FITTED[0]:
            pred = point_base.loc[use,'prediction'].to_numpy()
            contribution = point_base.loc[use,'RH_shap'].to_numpy()
            residual = np.nan
            draws = base_draws[:,use]
            weights = we[:,use]
        else:
            pred,contribution,residual = fit((x.loc[fitting,cols],data.CPM[fitting]),(x.loc[testing,cols],data.CPM[testing]),cols,depth,rounds)
            draws,weights = refit(x,data,fitting,testing,wt,we,cols,depth,rounds)
        metrics.append(dict(model=name,sample=sample,rows_train=int(fitting.sum()), exact_SHAP_max_error=residual,
                            **error_metrics(rows.CPM.to_numpy(),pred)))
        for sample_name,subg in [(sample,np.ones(len(rows),dtype=bool)),
                                  *(([('同一批两种分组共有站点日', standard_eval[testing])]) if name==FITTED[4] else [])]:
            sub_rows = rows.loc[subg]
            val,rep,w = contribution[subg],draws[:,subg],weights[:,subg]
            roots,curves=root_check(sub_rows,val,rep,w,mn,mx,anchor,name,sample_name,'日期块重训和重抽留出日期')
            root_rows.append(roots)
            curve_rows.extend(curves)
            band_rows.extend(signed_bands(sub_rows,val,rep,w,limits,name,sample_name,'留出期','日期块重训和重抽留出日期'))

        early_parts=[]
        for year in YEARS:
            start = pd.Timestamp(year,3,1)
            stop = pd.Timestamp(year+1,3,1)
            history = data.Date.lt(start).to_numpy()
            validation = data.Date.between(start,stop,inclusive='left').to_numpy()
            yh = (alternative_labels(data,history) if name==FITTED[4] else contexts(data,history))==2
            fit_i, test_i = history & yh, validation & yh
            _,value,_ = fit((x.loc[fit_i,cols],data.CPM[fit_i]),(x.loc[test_i,cols],data.CPM[test_i]),cols,depth,rounds)
            early_parts.append(data.loc[test_i,[*KEYS,'Day_RH']].assign(SHAP=value))
        early = pd.concat(early_parts,ignore_index=True)
        values = early.SHAP.to_numpy()
        no_draw = np.broadcast_to(values,(1,len(values)))
        early_result = signed_bands(early,values,no_draw,np.ones((1,len(early))),limits,name,sample,'早期逐年留出','点估计')
        for info in early_result:
            info['lower95'] = info['upper95'] = np.nan
        band_rows.extend(early_result)
        roots, _ = root_check(early,values,no_draw,np.ones((1,len(early))),mn,mx,anchor,name,sample,'早期逐年点估计')
        roots.update(n_found=np.nan, draws=np.nan)
        root_rows.append(roots)
        for key, rows in [('bands',band_rows),('roots',root_rows),('curves',curve_rows),('metrics',metrics)]:
            write_csv(pd.DataFrame(rows),outputs[key])
        print(name,'complete',flush=True)


if __name__=='__main__':
    main()
