"""Refit natural-day Changsha RH and solar TreeSHAP contrasts on calendar blocks."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib

from changsha_paired_rh_solar import block_draws, summarize
from compare_changsha_weather_day_windows import BASE, DEST, WEATHER, centered_weather
from audit_changsha_hourly_daily_rh_alignment import GRID, source_data
from fit_changsha_four_context_threshold import KEYS, blocks, contexts, sample_weights
from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, design_matrix, json, load_records, np, pd, write_csv, xgb


MODEL = DEST.with_name('model_with_accum')
OUT = MODEL / 'refits'
THRESHOLD = ROOT / 'outputs/changsha_four_states_threshold_20261130'
ACCUM = DEST.parent.parent / 'solar_alignment/ERA5逐格点日累计.csv'
FIELDS = ['Day_RH','Day_SSR']
REPEATS = 100
SEED = 20261203
WORKERS = 6


def inputs():
    data = load_records(SOURCE)
    config = json.loads((BASE/'建模元数据.json').read_text(encoding='utf-8'))['models']['weather_o3']
    protocol = json.loads((MODEL/'protocol.json').read_text(encoding='utf-8'))
    x, specs, _ = design_matrix(data)
    calendar = [c for c in specs['weather_o3'] if c in ['doy_sin','doy_cos','elapsed_years','CO3'] or c.startswith('site_')]
    columns = WEATHER + ['Day_SSR','Day_TP'] + calendar
    assert columns == protocol['original_columns'] and {'CPM','state','state_local'}.isdisjoint(columns)

    ref,_ = source_data()
    weather = centered_weather(data,ref,0)
    daily = pd.read_csv(ACCUM,parse_dates=['Date'])
    daily = daily[daily.window.eq('calendar_00_to_00')]
    assert daily.n_hour_endpoints.eq(24).all()
    grid = data[['Date']].assign(latitude=data.Lat.mul(4).round().div(4),longitude=data.Lon.mul(4).round().div(4))
    physical = grid.merge(daily,on=['Date',*GRID],how='left',validate='many_to_one')
    assert physical.Date.equals(data.Date) and physical[['ssr_24h_total','tp_24h_total']].notna().all().all()
    weather = weather.assign(Day_SSR=physical.ssr_24h_total/1e6, Day_TP=physical.tp_24h_total*1000)
    predictors = x[columns].assign(**weather).astype(np.float32)

    held = pd.read_csv(MODEL/'北京时间日界线_逐站点日预测与归因.csv',parse_dates=['Date'])
    training = data.Date.lt(TEST_START)
    train = data[training].reset_index(drop=True)
    test = data[~training].reset_index(drop=True)
    pd.testing.assert_frame_equal(test[KEYS],held[KEYS])
    np.testing.assert_array_equal(test.CPM,held.CPM)
    state = contexts(data.assign(VC10=predictors.ws10*predictors.Day_BLH),training.to_numpy())
    np.testing.assert_array_equal(state[~training],held.state_local)
    test['state_original'] = held.state
    test['state'] = held.state_local
    test['raw_Day_RH'] = test.Day_RH
    test[FIELDS] = predictors.loc[~training,FIELDS].to_numpy()
    assert len(train)==28342 and len(test)==7304 and not set(train.Date).intersection(test.Date)
    return train, test, predictors.loc[training].reset_index(drop=True), predictors.loc[~training].reset_index(drop=True), held, config


def exact_scores(model,test,columns):
    phi = model.predict(test,pred_contribs=True)
    pred = model.predict(test)
    np.testing.assert_allclose(phi.sum(axis=1,dtype=float),pred,rtol=2e-5,atol=.003)
    errors = np.max(np.abs(phi.sum(axis=1,dtype=float)-pred))
    return pred, phi[:,[columns.index(c) for c in FIELDS]], float(errors)


def refit(train,test,x,xt,archived,config):
    cols = x.columns.tolist()
    parameters = dict(config['parameters'],nthread=2)
    rounds = int(config['selection']['rounds'])
    evaluation = xgb.DMatrix(xt,nthread=2)
    fit = xgb.DMatrix(x,label=train.CPM,nthread=2)
    standard = xgb.train(parameters,fit,num_boost_round=rounds)
    pred,point,point_additivity = exact_scores(standard,evaluation,cols)
    old = archived[['local_day_00_'+f+'_SHAP' for f in FIELDS]].to_numpy()
    np.testing.assert_allclose(pred, archived.local_day_00, rtol=0, atol=1e-5)
    np.testing.assert_allclose(point,old,rtol=0,atol=1e-5)
    print('Natural-day archived predictions and both SHAP columns replayed',flush=True)

    train_blocks, held_blocks = blocks(train), blocks(test)
    train_n, test_n = len(train), len(test)
    phis = np.empty((REPEATS,test_n,len(FIELDS)),dtype=np.float32)
    train_weights = np.empty((REPEATS,train_n),dtype=np.int16)
    held_weights = np.empty((REPEATS,test_n),dtype=np.int16)
    training_row_numbers = np.arange(train_n)
    diagnostics = []

    def draw(rep):
        w_train = sample_weights(train_blocks,train_n,np.random.default_rng(SEED+rep))
        w_held = sample_weights(held_blocks,test_n,np.random.default_rng(SEED+10000+rep))
        repeated = np.repeat(training_row_numbers,w_train)
        used = xgb.DMatrix(x.iloc[repeated],label=train.CPM.iloc[repeated],nthread=2)
        model = xgb.train(parameters,used,num_boost_round=rounds)
        _, scores, additive = exact_scores(model,evaluation,cols)
        return rep,scores,w_train,w_held,additive

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(draw,i) for i in range(REPEATS)]
        for completed,job in enumerate(as_completed(jobs),start=1):
            rep, values, w_train, w_test, error = job.result()
            phis[rep], train_weights[rep], held_weights[rep] = values,w_train,w_test
            diagnostics.append(dict(replicate=rep+1, train_replicated_rows=int(w_train.sum()),
                                    train_unique_rows=int((w_train>0).sum()), holdout_replicated_rows=int(w_test.sum()),
                                    holdout_unique_rows=int((w_test>0).sum()), additivity_error=error))
            if completed%10==0:
                print(f'自然日固定参数重训 {completed}/{REPEATS}',flush=True)
    assert np.isfinite(phis).all() and len(diagnostics)==REPEATS
    write_csv(pd.DataFrame(diagnostics).sort_values('replicate'),OUT/'100次重训_样本量与加和误差.csv')
    np.savez_compressed(OUT/'100次重训逐条SHAP与抽样频数.npz', shaps=phis, train_weights=train_weights,
                       held_weights=held_weights, train_excel_row=train.source_excel_row.to_numpy(),
                       held_excel_row=test.source_excel_row.to_numpy())
    return point, phis, held_weights, dict(original_parameter_values=parameters, rounds=rounds,
                    point_prediction_archive_max_error=float(np.abs(pred-archived.local_day_00).max()),
                    point_attribution_archive_max_error=float(np.abs(point-old).max()), point_additivity_error=point_additivity,
                    train_blocks=sum(map(len,train_blocks)), holdout_blocks=sum(map(len,held_blocks)))


def summarize_draws(a):
    valid = a[np.isfinite(a)]
    assert len(valid)>=90
    lo, median, hi = np.quantile(valid,[.025,.5,.975])
    return dict(median=median,lo95=lo,hi95=hi,positive_fraction=np.mean(valid>0),valid_draws=len(valid))


def averages(simulated, weights):
    totals = weights.sum(axis=1)
    return np.divide(np.sum(simulated*weights,axis=1),totals,out=np.full(len(totals),np.nan),where=totals>0)


def contributions(test,point,phis,weights):
    previous = pd.read_csv(MODEL/'北京时间自然日_湿度辐射配对贡献.csv')
    previous = previous.loc[previous.source.eq('local_day_00')].reset_index(drop=True)
    edges = np.arange(0,101,10)
    location, draws = block_draws(test)
    current = summarize(test,point,None,None,test.Day_RH.to_numpy(),edges,'holdout',2,'RH10',location,draws)
    assert previous[['state','bin','n','dates','blocks','supported']].equals(current[['state','bin','n','dates','blocks','supported']])
    compare = ['rh','solar','difference','lo95','hi95','sim_lo','sim_hi']
    np.testing.assert_allclose(current[compare],previous[compare],rtol=1e-8,atol=1e-8)
    high = np.searchsorted(edges[1:-1],test.Day_RH.to_numpy(),side='right')+1
    delta = np.abs(phis[:,:,0].astype(float))-np.abs(phis[:,:,1].astype(float))
    results, replications = [], []
    for row in previous[previous.supported.eq(1)].itertuples(index=False):
        selected = test.state.eq(row.state).to_numpy() & (high==row.bin) & test.Day_RH.between(0,100).to_numpy()
        assert selected.sum()==row.n
        fixed = delta[:,selected].mean(axis=1)
        joined = averages(delta[:,selected],weights[:,selected])
        results.append({**row._asdict(), **{f'fixed_{k}':v for k,v in summarize_draws(fixed).items()},
                        **{f'joint_{k}':v for k,v in summarize_draws(joined).items()}})
        replications.extend(dict(state=row.state,bin=row.bin,low=row.low,high=row.high,
                                 replicate=rep+1,fixed=a,joint=b) for rep,(a,b) in enumerate(zip(fixed,joined)))
    table = pd.DataFrame(results)
    assert len(table)==21
    table['refit_lo'] = table.joint_lo95
    table['refit_hi'] = table.joint_hi95
    table['concordant_positive'] = table.sim_lo.gt(0)&table.fixed_lo95.gt(0)&table.joint_lo95.gt(0)
    pair = pd.DataFrame(replications)
    summary = {name:int(count.sum()) for name,count in dict(point=table.difference.gt(0), conditional_simultaneous=table.sim_lo.gt(0),
        fixed_train_refit=table.fixed_lo95.gt(0), joint_bootstrap_pointwise=table.joint_lo95.gt(0),
        positive_by_all_interval_types=table.concordant_positive).items()}
    for method in ['fixed','joint']:
        rates = pair.pivot(index='replicate',columns=['state','bin'],values=method)
        summary[method+'_all_21_positive_draws'] = int(rates.gt(0).all(axis=1).sum())
    return table,pair,summary


def signed_window_contrasts(test,point,phis,weights):
    cfg = pd.read_csv(THRESHOLD/'followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    views = {'original_labels_and_RH': (test.state_original,test.raw_Day_RH),
             'natural_labels_and_RH': (test.state,test.Day_RH)}
    rows = []
    for name,(state,rh) in views.items():
        components = {}
        for label,lo,hi in [('lower',cfg.left_rh_low,cfg.left_rh_high),('higher',cfg.right_rh_low,100.)]:
            select = (state.eq(2)&rh.between(lo,hi)).to_numpy()
            a = point[select,0].mean(dtype=float)
            fixed = phis[:,select,0].mean(axis=1,dtype=float)
            joint = averages(phis[:,select,0].astype(float),weights[:,select])
            components[label] = (a,fixed,joint)
            rows.append(dict(scope=name,window=label,rh_low=lo,rh_high=hi,n=int(select.sum()),
                             dates=test.Date[select].nunique(),point=a,
                             **{f'fixed_{k}':v for k,v in summarize_draws(fixed).items()},
                             **{f'joint_{k}':v for k,v in summarize_draws(joint).items()}))
        a, fixed, joint = [hi-lo for hi,lo in zip(components['higher'],components['lower'])]
        rows.append(dict(scope=name,window='higher_minus_lower',point=a,
                         **{f'fixed_{k}':v for k,v in summarize_draws(fixed).items()},
                         **{f'joint_{k}':v for k,v in summarize_draws(joint).items()}))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train,test,x,xt,archive,config = inputs()
    point,phis,weights,replay = refit(train,test,x,xt,archive,config)
    table,bins,survey = contributions(test,point,phis,weights)
    signed = signed_window_contrasts(test,point,phis,weights)
    write_csv(table,OUT/'自然日21个支持分箱_配对贡献与重训区间.csv')
    write_csv(bins,OUT/'自然日21个支持分箱_各次重训贡献.csv')
    write_csv(signed,OUT/'固定湿度窗口_有符号归因重训区间.csv')
    fields = ['state','low','high','difference','sim_lo','sim_hi','fixed_lo95','fixed_hi95','joint_lo95','joint_hi95']
    print(table[table.state.eq(2)][fields].round(4).to_string(index=False),flush=True)
    print(survey,flush=True)
    print(signed.round(4).to_string(index=False),flush=True)
    meta = dict(repeats=REPEATS, seed=SEED, held_seed_offset=10000, block_days=14, train_rows=len(train), held_rows=len(test),
                blocks='nonoverlap 14 consecutive calendar days stratified within study year and season, last shorter block retained',
                training_draw='literal row duplication for 14-day calendar blocks selected with replacement independently within each stratum',
                fixed_interval='2.5/97.5 percentiles across train refits preserving same heldout rows; a pointwise interval',
                joint_interval='2.5/97.5 percentiles across train refits with independent heldout date-block resampling; a pointwise interval',
                conditional_simultaneous='from existing 2000 heldout 14-day date block redraws over 21 prespecified supported bins conditional on original model',
                state='fixed original chronological split using local ventilation and observed concentration station×season trained medians',
                inputs='fixed local-day design including daily net radiation in MJ/m2 and precipitation mm; scenario labels used for holdout stratification',
                predictor_columns=x.columns.tolist(),
                sources_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [SOURCE,ACCUM,MODEL/'北京时间自然日_湿度辐射配对贡献.csv']},
                shares=survey,replay=replay)
    (OUT/'protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
