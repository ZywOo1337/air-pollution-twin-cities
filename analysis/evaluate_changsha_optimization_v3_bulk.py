"""Read-only numerical audit of the frozen 2026-11-12 model-development runs.

No estimator is fitted here. Partial mode audits sealed folds only; final scores
require all 14 weather, 14 CatBoost and 28 richer-information folds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from time import perf_counter

for _option in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_option, '1')

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, load_records, design_matrix
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
import evaluate_changsha_optimization_20261112 as science
from evaluate_changsha_dual_targets_v2 import sha, read_json, save_json, save_csv, assert_keys, thresholds, period

BASE = ROOT / 'outputs/changsha_optimization_20261112'
OUT = BASE / '独立评价'
MAIN = BASE / '模型训练'
CB = BASE / 'CatBoost对照'
BG = BASE / '污染背景参照'
KEYS = ['source_excel_row', 'Site', 'Date']
YEARS = list(range(2018, 2025))
TARGETS = ['CPM', 'CO3']
STRATEGIES = ['global', 'season_gate', 'direct', 'hybrid', 'xgb_expanding', 'trend_ridge', 'tail_selected', 'tail_factor2']
TOL = .003
LEGACY_EVALUATOR = Path(__file__).with_name('evaluate_changsha_optimization_v3.py')
LEGACY_EVALUATOR_SHA = 'e5be261b614a503d6814d3696686c7aa133bcd751f1e969decc3fc9d374d0672'
BENCHMARK = ROOT / 'tmp/audit_batch_benchmark/benchmark_result.json'
LEGACY_CACHE_REUSED = {}


def execution_revision():
    if sha(LEGACY_EVALUATOR) != LEGACY_EVALUATOR_SHA:
        raise AssertionError('Frozen legacy evaluator changed.')
    benchmark = read_json(BENCHMARK)
    if (benchmark['status'] != 'complete' or benchmark['fits_performed'] != 0
            or benchmark['comparisons']['whole_vs_two256_max_abs'] != 0
            or benchmark['comparisons']['whole_vs_original_saved_max_abs'] != 0):
        raise AssertionError('Exact bulk equivalence evidence is missing.')
    for name, expected in benchmark['artifacts_sha256'].items():
        if sha(BENCHMARK.parent/name) != expected:
            raise AssertionError('Batch equivalence artifact changed.')
    return {'scope': 'execution batching only; complete all-row native Exact SHAP retained',
            'legacy_evaluator_path': str(LEGACY_EVALUATOR),
            'legacy_evaluator_sha256': LEGACY_EVALUATOR_SHA,
            'active_evaluator_path': str(Path(__file__).resolve()),
            'active_evaluator_sha256': sha(__file__),
            'CatBoost_batch': 'one complete selected-route Pool per model; original256 segmentation removed',
            'CatBoost_thread_count': 1, 'shap_calc_type': 'Exact',
            'row_sampling': False, 'tolerances_changed': False,
            'training_or_selection_changed': False,
            'benchmark_path': str(BENCHMARK), 'benchmark_sha256': sha(BENCHMARK),
            'legacy_cache_units_inherited': len(LEGACY_CACHE_REUSED),
            'legacy_cache_provenance': LEGACY_CACHE_REUSED.copy()}


def csv(path):
    return pd.read_csv(path, parse_dates=['Date'] if 'Date' in pd.read_csv(path, nrows=0).columns else None,
                       float_precision='round_trip')


def close(actual, expected, tol=1e-5):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape:
        raise AssertionError(f'Shape mismatch {a.shape} != {b.shape}')
    if not np.allclose(a, b, rtol=0, atol=tol, equal_nan=True):
        raise AssertionError(f'Numerical mismatch, max absolute {np.nanmax(np.abs(a-b))}')
    return float(np.nanmax(np.abs(a-b))) if a.size else 0.


def self_signature(protocol):
    body = {k: v for k, v in protocol.items() if k != 'signature'}
    signature = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True,
                                          default=science.native if hasattr(science, 'native') else str).encode()).hexdigest()
    if signature != protocol['signature']:
        raise AssertionError('Invalid producer self-signature.')


def freeze_bindings():
    # Path bindings do not revise any scientific rule in the separately frozen file.
    scientific = read_json(OUT / '评价科学协议.json')
    if scientific != science.scientific_protocol():
        raise AssertionError('Frozen scientific protocol/reference changed.')
    paths = {'main_protocol': MAIN / '运行协议.json', 'main_schema': MAIN / '输出schema与模型描述.json',
             'catboost_protocol': CB / 'CatBoost实验协议.json', 'background_protocol': BG / '运行协议.json',
             'background_schema': BG / '输出schema与模型描述.json',
             'scientific_protocol': OUT / '评价科学协议.json'}
    bindings = {'version': 'immutable-producer-bindings-v3',
                'paths': {k: str(v.resolve()) for k, v in paths.items()},
                'sha256': {k: sha(v) for k, v in paths.items()},
                'completed_units_required': {'main': 14, 'catboost': 14, 'background': 28}}
    path = OUT / '生产结果接口绑定.json'
    if path.exists():
        if read_json(path) != bindings:
            raise AssertionError('Producer path/schema binding changed.')
    else:
        save_json(bindings, path)
    protocols = (read_json(paths['main_protocol']), read_json(paths['catboost_protocol']),
                 read_json(paths['background_protocol']))
    main, cb, bg = protocols
    for p in (main, bg):
        self_signature(p)
    if sha(SOURCE) != scientific['source_sha256'] or main['source_sha256'] != sha(SOURCE):
        raise AssertionError('Source fingerprint changed.')
    for p, field in [(main, 'helper_script_sha256'), (cb, 'helper_sha256')]:
        for name, expected in p[field].items():
            if sha(ROOT / 'analysis' / name) != expected:
                raise AssertionError('Producer helper changed: ' + name)
    for name, expected in [('train_changsha_weather_optimization_v3.py', main['script_sha256_at_start']),
                           ('train_changsha_catboost_comparison_v3.py', cb['comparison_script_sha256']),
                           ('train_changsha_pollution_background_v3.py', bg['script_sha256'])]:
        if sha(ROOT / 'analysis' / name) != expected:
            raise AssertionError('Frozen training code changed: ' + name)
    cny = BASE / '春节日期_2015至2025_官方核对.csv'
    if not sha(cny) == main['CNY_table_sha256'] == cb['official_CNY_dates_sha256'] == bg['CNY_table_sha256']:
        raise AssertionError('Official CNY table changed.')
    if bg['main_weather_protocol_sha256'] != sha(paths['main_protocol']):
        raise AssertionError('Background bound to a different weather protocol.')
    return protocols, bindings


def rebuild_features(main, cb, bg):
    data = load_records(SOURCE)
    base, _, _ = design_matrix(data)
    setting = main['configurations']['CPM__weather_history_physics_calendar49']
    cols = setting['features']
    oldcols = cols[:35]
    x = base[oldcols[:26]].copy()
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    audit = []
    for site, part in data.groupby('Site', sort=True):
        raw = part.set_index('Date').reindex(calendar)
        for field in ['Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR', 'Day_TP']:
            previous = raw[field].shift(1)
            definitions = ({f'hist_{field}_sum_prev3': previous.rolling(3, min_periods=3).sum()}
                           if field == 'Day_TP' else
                           {f'hist_{field}_lag1': previous,
                            f'hist_{field}_mean_prev3': previous.rolling(3, min_periods=3).mean()})
            for name, values in definitions.items():
                x.loc[part.index, name] = values.reindex(part.Date).to_numpy()
                audit.append({'Site': site, 'feature': name, 'latest_source_offset': -1,
                              'n_missing': int(values.reindex(part.Date).isna().sum())})
    x = x[oldcols].astype(np.float32)
    x['VC_proxy'] = x.ws10.astype(float) * x.Day_BLH.astype(float)
    temp = x.Day_T2m.to_numpy(dtype=float)
    x['VPD_proxy'] = .6108 * np.exp(17.27*temp/(temp+237.3)) * (1-np.clip(x.Day_RH.to_numpy(dtype=float), 0, 100)/100)
    for site, part in data.groupby('Site', sort=True):
        raw = x.loc[part.index].set_axis(pd.DatetimeIndex(part.Date)).reindex(calendar)
        for source, window, op, name in [('VC_proxy', 3, 'mean', 'hist_VC_proxy_mean_prev3'),
             ('ws10', 3, 'mean', 'hist_ws10_mean_prev3'), ('Day_TP', 7, 'sum', 'hist_Day_TP_sum_prev7'),
             ('Day_SSR', 7, 'mean', 'hist_Day_SSR_mean_prev7')]:
            rolling = raw[source].shift(1).rolling(window, min_periods=window)
            values = getattr(rolling, op)().reindex(part.Date)
            x.loc[part.index, name] = values.to_numpy()
            audit.append({'Site': site, 'feature': name, 'latest_source_offset': -1,
                          'n_missing': int(values.isna().sum())})
    x['doy2_sin'] = 2*x.doy_sin.astype(float)*x.doy_cos.astype(float)
    x['doy2_cos'] = x.doy_cos.astype(float)**2-x.doy_sin.astype(float)**2
    table = pd.read_csv(BASE/'春节日期_2015至2025_官方核对.csv', parse_dates=['CNY_date'])
    expected_cny = ['2015-02-19','2016-02-08','2017-01-28','2018-02-16','2019-02-05',
                    '2020-01-25','2021-02-12','2022-02-01','2023-01-22','2024-02-10','2025-01-29']
    if table.calendar_year.tolist() != list(range(2015,2026)) or table.CNY_date.dt.strftime('%Y-%m-%d').tolist() != expected_cny:
        raise AssertionError('Official preknown calendar dates differ.')
    cny = data.Date.dt.year.map(table.set_index('calendar_year').CNY_date)
    phase = (data.Date-cny).dt.days
    x['cny_relative_day'] = phase.where(phase.between(-21,21),32)
    x['cny_eve'], x['cny_day0'], x['cny_week0_6'] = phase.eq(-1).astype(float), phase.eq(0).astype(float), phase.between(0,6).astype(float)
    week = 2*np.pi*data.Date.dt.dayofweek/7
    x['weekday_sin'], x['weekday_cos'] = np.sin(week), np.cos(week)
    x = x[cols].astype(np.float32)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(x,index=True).to_numpy().tobytes()).hexdigest()
    if fingerprint != main['feature_matrix_sha256'] or fingerprint != cb['feature_matrix_sha256']:
        raise AssertionError('Independent49-feature fingerprint differs.')
    if len(x.columns) != 49 or any('CPM' in c or 'CO3' in c for c in x):
        raise AssertionError('Weather information boundary failed.')
    bx = x.copy()
    for site, part in data.groupby('Site',sort=True):
        raw = part.set_index('Date').reindex(calendar)
        for target in TARGETS:
            previous = raw[target].shift(1)
            values = {f'state_{target}_lag1': previous,
                      f'state_{target}_mean_prev3': previous.rolling(3,min_periods=3).mean(),
                      f'state_{target}_mean_prev7': previous.rolling(7,min_periods=7).mean()}
            for name, series in values.items():
                bx.loc[part.index,name] = series.reindex(part.Date).to_numpy()
                audit.append({'Site':site,'feature':name,'latest_source_offset':-1,
                              'n_missing':int(series.reindex(part.Date).isna().sum())})
    bx['CO3'], bx['CPM'] = data.CO3, data.CPM
    bx = bx.astype(np.float32)
    if hashlib.sha256(np.ascontiguousarray(bx.to_numpy(np.float32)).tobytes()).hexdigest() != bg['feature_sha256']:
        raise AssertionError('Independent background-feature fingerprint differs.')
    ref = data[data.custom_year.between(2018,2024)].reset_index(drop=True)
    if len(ref) != 24974 or len(data)-len(ref) != 10672:
        raise AssertionError('Common OOF/warmup row count differs.')
    return data, x, bx, ref, pd.DataFrame(audit)


def validate_seal(folder, checkpoint, signature, cb=False):
    seal = read_json(checkpoint)
    if seal['protocol_sha256' if cb else 'signature'] != signature:
        raise AssertionError('Checkpoint signature mismatch.')
    artifacts = seal['output_sha256' if cb else 'artifact_sha256']
    for name, expected in artifacts.items():
        if sha(folder/name) != expected:
            raise AssertionError('Sealed artifact changed: '+str(folder/name))
    return seal


def check_rows(part, data, year, target):
    start, stop = period(year)
    train, test = data.Date.lt(start), data.Date.ge(start)&data.Date.lt(stop)
    expected = data.loc[test].reset_index(drop=True)
    assert_keys(part,expected)
    for field in ['CPM','CO3','custom_year']:
        close(part[field],expected[field],1e-7)
    if part.Regime_code.tolist()!=expected.Regime_code.tolist():
        raise AssertionError('Source regime metadata differs.')
    if part.get_season.tolist() != expected.get_season.tolist():
        raise AssertionError('Source seasons differ.')
    close(part.target_value,expected[target],1e-7)
    if not part.outer_year.eq(year).all() or not part.target.eq(target).all():
        raise AssertionError('Fold identity mismatch.')
    if data.loc[train,'Date'].max() >= expected.Date.min():
        raise AssertionError('Outer chronology overlap.')
    return train,test


def medians(data,target,train,test):
    prior = data.loc[train]
    current = data.loc[test]
    season = current.get_season.map(prior.groupby('get_season')[target].median()).to_numpy(float)
    lookup = prior.groupby(['Site','get_season'])[target].median()
    local = lookup.reindex(pd.MultiIndex.from_frame(current[['Site','get_season']])).to_numpy(float)
    local = np.where(np.isfinite(local),local,season)
    return season,np.where(np.isfinite(local),local,prior[target].median())


def main_selection(folder,info,data,protocol):
    curves=csv(folder/'全部候选完整学习曲线.csv.gz')
    summary=csv(folder/'全部候选五选择器摘要.csv')
    catalog=protocol['candidate_catalog'];selectors=['pooled',*SEASONS]
    stages=sorted(curves.budget.unique())
    if stages not in [[1000],[1000,2000]]:raise AssertionError('Invalid main budgets.')
    result={}
    if len(summary)!=len(stages)*39*5:raise AssertionError('Main summary row count differs.')
    for budget in stages:
        stage=curves[curves.budget.eq(budget)];options=[]
        if set(stage.candidate_id)!=set(c['candidate_id'] for c in catalog):raise AssertionError('Incomplete39 candidates.')
        for candidate in catalog:
            p=stage[stage.candidate_id.eq(candidate['candidate_id'])]
            expected=[0] if candidate['family']=='ridge' else list(range(1,int(budget)+1))
            if p['round'].tolist()!=expected:raise AssertionError('Incomplete candidate curve.')
            for s in selectors:
                mean=(p[f'inner1_{s}_RMSE'].to_numpy()+p[f'inner2_{s}_RMSE'].to_numpy())/2
                close(mean,p[f'mean_{s}_RMSE'],2e-8)
                ix=int(mean.argmin());r=int(p.iloc[ix]['round'])
                saved=summary[summary.budget.eq(budget)&summary.candidate_id.eq(candidate['candidate_id'])&summary.selector.eq(s)]
                if len(saved)!=1 or int(saved.iloc[0].rounds)!=r:raise AssertionError('Candidate optimum differs.')
                close([saved.iloc[0].mean_inner_RMSE],[mean[ix]],2e-7)
                options.append({**candidate,'selector':s,'rounds':r,'score':float(mean[ix])})
        winners={s:min([r for r in options if r['selector']==s],key=lambda r:(r['score'],r['candidate_order'])) for s in selectors}
        if budget==1000:
            trigger=any(r['family']!='ridge' and r['rounds']>=950 for r in winners.values())
            if trigger!=(len(stages)==2):raise AssertionError('Main extension rule differs.')
        result={'global':winners['pooled'],'season_gate':{s:winners[s] for s in SEASONS}}
        for name,family,policy in [('direct','direct',None),('hybrid','hybrid',None),('xgb_expanding','direct','expanding'),('trend_ridge','ridge',None)]:
            result[name]=min([r for r in options if r['selector']=='pooled' and r['family']==family and (policy is None or r['policy']==policy)],key=lambda r:(r['score'],r['candidate_order']))
    def compare(a,b):
        if a['candidate_id']!=b['candidate_id'] or a['rounds']!=b['rounds']:raise AssertionError('Main chosen route differs.')
        close([a['score']],[b['mean_inner_RMSE']],2e-7)
    for name,row in result.items():
        if name=='season_gate':
            for s in SEASONS:compare(row[s],info['selection'][name][s])
        else:compare(row,info['selection'][name])
    audit=csv(folder/'内层拟合与日期审计.csv')
    for row in audit.itertuples(index=False):
        start,stop=period(int(row.inner_year));train=data.Date.lt(start)
        if row.policy=='recent3':train &= data.Date.ge(start-pd.DateOffset(years=3))
        valid=data.Date.ge(start)&data.Date.lt(stop)
        if int(row.inner_year) not in [info['outer_year']-2,info['outer_year']-1] or stop>period(info['outer_year'])[0]:raise AssertionError('Inner chronology differs.')
        if int(row.n_training)!=int(train.sum()) or int(row.n_validation)!=int(valid.sum()):raise AssertionError('Inner counts differ.')
        for field,expected in [('training_first',data.loc[train,'Date'].min()),('training_last',data.loc[train,'Date'].max()),('validation_first',data.loc[valid,'Date'].min()),('validation_last',data.loc[valid,'Date'].max())]:
            if pd.Timestamp(getattr(row,field))!=expected:raise AssertionError('Inner date endpoints differ.')
    if len(audit)!=len(stages)*39*2:raise AssertionError('Inner audit incomplete.')
    tail=csv(folder/'尾部策略内层选择.csv')
    if tail.inner_year.tolist()!=[info['outer_year']-2,info['outer_year']-1]:raise AssertionError('Tail inner years differ.')
    selected=result['global']
    for row in tail.itertuples(index=False):
        start,stop=period(row.inner_year);mask=data.Date.lt(start)
        if selected['policy']=='recent3':mask &= data.Date.ge(start-pd.DateOffset(years=3))
        threshold=data.loc[mask,info['target']].quantile(.9)
        close([row.threshold_P90],[threshold],1e-7)
        valid=data.Date.ge(start)&data.Date.lt(stop)
        if row.n_training!=int(mask.sum()) or row.n_validation!=int(valid.sum()) or row.n_P90_validation!=int((valid&data[info['target']].ge(threshold)).sum()):raise AssertionError('Tail date/count mask differs.')
        field='inner1_RMSE' if row.inner_year==info['outer_year']-2 else 'inner2_RMSE'
        close([row.baseline_RMSE],[info['selection']['global'][field]],1e-5)
    adopt=selected['family']!='ridge' and tail.factor2_RMSE.mean()<=1.02*tail.baseline_RMSE.mean() and tail.factor2_P90_RMSE.mean()<tail.baseline_P90_RMSE.mean()
    if bool(adopt)!=info['tail_inner_selection']['adopt_factor2']:raise AssertionError('Tail adoption differs.')
    if info['routes']['tail_selected'] != info['routes']['tail_factor2' if adopt else 'global']:raise AssertionError('Outer tail route differs.')
    return {'budgets':stages,'inner_rows':len(audit),'tail_adopted':bool(adopt),'tail_weighted_inner_native_models_saved':False}


def tree_contributions(model,design,columns,groups):
    prediction=[];pieces=[]
    for start in range(0,len(design),512):
        matrix=xgb.DMatrix(design.iloc[start:start+512][columns],nthread=1)
        prediction.append(model.predict(matrix).astype(float))
        pieces.append(model.predict(matrix,pred_contribs=True,approx_contribs=False).astype(float))
    pred=np.concatenate(prediction);phi=np.vstack(pieces)
    out=np.column_stack([phi[:,[columns.index(c) for c in members if c in columns]].sum(axis=1) for members in groups.values()])
    close(out.sum(axis=1)+phi[:,-1],pred,TOL)
    return pred,out,phi[:,-1]


def audit_main(folder,protocol,data,x):
    year=int(folder.parent.name);target=folder.name
    seal=validate_seal(folder,folder/'完成校验.json',protocol['signature'])
    info=read_json(folder/'模型与训练参数.json');part=csv(folder/'OOF预测.csv')
    train,test=check_rows(part,data,year,target)
    setting=protocol['configurations'][target+'__weather_history_physics_calendar49']
    if info['features']!=setting['features'] or info['groups']!=setting['groups']:raise AssertionError('Main feature/group binding differs.')
    selection=main_selection(folder,info,data,protocol)
    design=x.loc[test];groups=setting['groups'];predictions={};components={};replay_error=0.;shap_error=0.
    for key,desc in info['pipelines'].items():
        fit=data.Date.lt(period(year)[0])
        if desc['policy']=='recent3':fit &= data.Date.ge(period(year)[0]-pd.DateOffset(years=3))
        if desc['n_training']!=int(fit.sum()) or pd.Timestamp(desc['training_last'])!=data.loc[fit,'Date'].max():raise AssertionError('Pipeline training window differs.')
        linear=np.zeros((len(part),len(groups)));lb=np.zeros(len(part));lp=np.zeros(len(part))
        if desc['ridge_model_path']:
            ridge=joblib.load(desc['ridge_model_path']);names=ridge['feature_names']
            if names!=setting['trend_features']:raise AssertionError('Ridge feature order differs.')
            values=ridge['scaler'].transform(design[names].astype(np.float64));center=np.asarray(ridge['training_scaled_mean'])
            actual_mean=x.loc[train,names].astype(np.float64).mean().to_numpy()
            close(ridge['scaler'].mean_,actual_mean,1e-9)
            phi=(values-center)*ridge['ridge'].coef_
            for j,members in enumerate(groups.values()):linear[:,j]=phi[:,[names.index(c) for c in members if c in names]].sum(axis=1)
            lb[:]=ridge['ridge'].intercept_+np.dot(center,ridge['ridge'].coef_)
            lp=ridge['ridge'].predict(values)
            close(linear.sum(axis=1)+lb,lp,1e-8)
        tree=np.zeros_like(linear);tb=np.zeros(len(part));tp=np.zeros(len(part))
        if desc['model_path']:
            model=xgb.Booster(params={'nthread':1});model.load_model(desc['model_path'])
            names=desc['tree_features']
            expected=setting['features'] if desc['family']=='direct' else setting['residual_features']
            if names!=expected or model.feature_names!=names or model.num_boosted_rounds()!=desc['rounds']:raise AssertionError('Tree definition differs.')
            tp,tree,tb=tree_contributions(model,design,names,groups)
        components[key]={'linear':linear,'tree':tree,'group':linear+tree,'linear_bias':lb,'tree_bias':tb,'linear_prediction':lp,'tree_prediction':tp,'prediction':lp+tp}
        predictions[key]=lp+tp
    for name in STRATEGIES:
        expected_route=np.asarray([info['routes'][name][s] for s in part.get_season]) if name=='season_gate' else np.repeat(info['routes'][name],len(part))
        if expected_route.tolist()!=part['route_'+name].tolist():raise AssertionError('Calendar route mismatch.')
        prediction=np.array([predictions[k][i] for i,k in enumerate(expected_route)])
        replay_error=max(replay_error,close(part['pred_'+name],prediction))
        table=csv(folder/f'OOF_可加解释_{name}.csv');assert_keys(table,part)
        if table.pipeline_id.tolist()!=expected_route.tolist():raise AssertionError('SHAP route differs.')
        for key in np.unique(expected_route):
            use=expected_route==key;c=components[key]
            for prefix in ['linear','tree','group']:
                shap_error=max(shap_error,close(table.loc[use,[prefix+'::'+g for g in groups]],c[prefix][use],TOL))
            for field in ['linear_bias','tree_bias','linear_prediction','tree_prediction','prediction']:
                shap_error=max(shap_error,close(table.loc[use,field],c[field][use],TOL))
        close(table[['group::'+g for g in groups]].sum(axis=1)+table.linear_bias+table.tree_bias,prediction,TOL)
    seasonal,local=medians(data,target,train,test)
    close(part.pred_season_median,seasonal);close(part.pred_site_season_median,local)
    return part,{'producer':'main','target':target,'year':year,'spec':'met_calendar49','status':'PASS',
                 'n_rows':len(part),'pipelines':len(predictions),'replay_max_abs':replay_error,'SHAP_max_abs':shap_error,**selection}


def simple_selection(folder,year,kind,protocol,data):
    if kind=='background':
        stages=sorted(int(p.name.split('_')[-1].split('.')[0]) for p in folder.glob('完整内层曲线_*.csv.gz'))
        grid=protocol['grid'];selectors=['global',*SEASONS];trigger_at=950
    else:
        choice=read_json(folder/'路线选择.json');stages=[r['budget'] for r in choice['stages']]
        grid=protocol['grid'];selectors=['global',*SEASONS];trigger_at=1520
    winners={}
    for budget in stages:
        options=[]
        if kind=='background':
            curves=csv(folder/f'完整内层曲线_{budget}.csv.gz')
            if len(curves)!=6*2*5*budget or set(curves.inner_year)!={year-2,year-1} or set(curves.candidate)!=set(range(6)):raise AssertionError('Background curve shape differs.')
        for pos,candidate in enumerate(grid):
            cid=pos if kind=='background' else candidate['candidate']
            pair=[]
            for iy in [year-2,year-1]:
                if period(iy)[1]>period(year)[0]:raise AssertionError('Inner/outer overlap.')
                if kind=='background':
                    for s in selectors:
                        part=curves[curves.candidate.eq(cid)&curves.inner_year.eq(iy)&curves.selector.eq(s)]
                        if part['round'].tolist()!=list(range(1,budget+1)):raise AssertionError('Incomplete background curve.')
                    pair.append({s:curves[curves.candidate.eq(cid)&curves.inner_year.eq(iy)&curves.selector.eq(s)].RMSE.to_numpy() for s in selectors})
                else:
                    cache=CB/'内层缓存'/folder.parent.name/str(year)/str(budget)/f'C{cid}'/str(iy)
                    p=csv(cache/'逐轮RMSE.csv');seal=read_json(cache/'inner_checkpoint.json')
                    if seal['protocol_sha256']!=sha(CB/'CatBoost实验协议.json'):raise AssertionError('CatBoost inner protocol differs.')
                    for name,expected in seal['output_sha256'].items():
                        if sha(cache/name)!=expected:raise AssertionError('CatBoost inner artifact changed.')
                    start,stop=period(iy);train=data.Date.lt(start);valid=data.Date.ge(start)&data.Date.lt(stop)
                    if seal['n_train']!=int(train.sum()):raise AssertionError('CatBoost inner training count differs.')
                    for field,expected in [('train_first',data.loc[train,'Date'].min()),('train_last',data.loc[train,'Date'].max()),('validation_first',data.loc[valid,'Date'].min()),('validation_last',data.loc[valid,'Date'].max())]:
                        if pd.Timestamp(seal[field])!=expected:raise AssertionError('CatBoost inner chronology differs.')
                    if p['round'].tolist()!=list(range(1,budget+1)):raise AssertionError('Incomplete CatBoost curve.')
                    pair.append({s:p[s+'_RMSE'].to_numpy() for s in selectors})
            for s in selectors:
                mean=(pair[0][s]+pair[1][s])/2;ix=int(mean.argmin())
                options.append({'candidate':cid,'rounds':ix+1,'score':float(mean[ix]),'selector':s})
        winners={s:min([r for r in options if r['selector']==s],key=lambda r:(r['score'],r['candidate'])) for s in selectors}
        if budget==stages[0] and any(r['rounds']>=trigger_at for r in winners.values())!=(len(stages)==2):raise AssertionError('Extension rule differs.')
    return winners,stages


def audit_background(folder,protocol,data,x):
    year=int(folder.parent.name);target,spec=folder.name.split('__')
    validate_seal(folder,folder/'完成校验.json',protocol['signature'])
    info=read_json(folder/'模型与选择.json');part=csv(folder/'OOF预测.csv')
    train,test=check_rows(part,data,year,target)
    expected=protocol['features'][target+'__'+spec]
    if info['columns']!=expected['columns'] or info['groups']!=expected['groups']:raise AssertionError('Background feature/group mapping differs.')
    if target in expected['columns'] or len(expected['columns'])!=(55 if spec=='history55' else 56):raise AssertionError('Information boundary failure.')
    winners,budgets=simple_selection(folder,year,'background',protocol,data)
    for s,row in winners.items():
        saved=info['selected'][s]
        if saved['candidate']!=row['candidate'] or saved['rounds']!=row['rounds']:raise AssertionError('Background selection differs.')
        close([saved['inner_RMSE']],[row['score']],2e-7)
    models={};replay=0.;serror=0.
    for s,row in winners.items():
        key=(row['candidate'],row['rounds'])
        if key not in models:
            model=xgb.Booster(params={'nthread':1});model.load_model(folder/info['models'][str(key)])
            if model.feature_names!=expected['columns'] or model.num_boosted_rounds()!=row['rounds']:raise AssertionError('Background native model differs.')
            models[key]=tree_contributions(model,x.loc[test],expected['columns'],expected['groups'])
    for route in ['global','season_gate']:
        table=csv(folder/f'OOF分组SHAP_{route}.csv');assert_keys(table,part)
        for season in SEASONS:
            use=part.get_season.eq(season).to_numpy();row=winners['global' if route=='global' else season]
            prediction,phi,bias=models[(row['candidate'],row['rounds'])]
            replay=max(replay,close(part.loc[use,'pred_'+route],prediction[use]))
            serror=max(serror,close(table.loc[use,list(expected['groups'])],phi[use],TOL),close(table.loc[use,'SHAP_bias'],bias[use],TOL))
            close(table.loc[use,list(expected['groups'])].sum(axis=1)+table.loc[use,'SHAP_bias'],prediction[use],TOL)
    _,local=medians(data,target,train,test);close(part.pred_site_season,local)
    lag=x.loc[test,'state_'+target+'_lag1'].to_numpy(float)
    close(part.pred_persistence,np.where(np.isfinite(lag),lag,local))
    return part,{'producer':'background','target':target,'year':year,'spec':spec,'status':'PASS','n_rows':len(part),'budgets':budgets,'replay_max_abs':replay,'SHAP_max_abs':serror}


def audit_catboost(folder,protocol,data,x):
    sys.path.insert(0,str(ROOT/'.optimization_libs_20261112'))
    from catboost import CatBoostRegressor,Pool
    year=int(folder.name);target=folder.parent.name
    cp=validate_seal(folder,folder/'checkpoint.json',sha(CB/'CatBoost实验协议.json'),cb=True)
    part=csv(folder/'OOF逐站日预测.csv');check_rows(part,data,year,target)
    winners,budgets=simple_selection(folder,year,'catboost',protocol,data)
    for s,row in winners.items():
        saved=cp['route_choices'][s]
        if saved['candidate']!=row['candidate'] or saved['selected_round']!=row['rounds']:raise AssertionError('CatBoost selection differs.')
        close([saved['joint_inner_RMSE']],[row['score']],2e-7)
    design=x.loc[data.custom_year.eq(year)].reset_index(drop=True);groups=protocol['settings'][target]['groups']
    values=np.load(folder/'原生精确SHAP.npz');close(values['source_excel_row'],part.source_excel_row,0)
    if values['feature_names'].tolist()!=list(x):raise AssertionError('CatBoost SHAP columns differ.')
    grouped=csv(folder/'分组SHAP.csv');replay=0.;serror=0.;cache={}
    for route,prefix in [('global','global'),('season_gate','season')]:
        expected_ids=np.array([f'C{winners[s]["candidate"]}_R{winners[s]["rounds"]}' for s in part.get_season]) if route=='season_gate' else np.repeat(f'C{winners["global"]["candidate"]}_R{winners["global"]["rounds"]}',len(part))
        if part[prefix+'_model_id'].tolist()!=expected_ids.tolist():raise AssertionError('CatBoost calendar route differs.')
        saved=values[route+'_values'];table=grouped[grouped.route.eq(route)].reset_index(drop=True);assert_keys(table,part)
        for key in np.unique(expected_ids):
            use=expected_ids==key
            if key not in cache:
                model=CatBoostRegressor();model.load_model(str(folder/(key+'.cbm')))
                if model.feature_names_!=list(x):raise AssertionError('CatBoost model feature names differ.')
                cache[key]=model
            model=cache[key];pred=model.predict(Pool(design.loc[use]),thread_count=1)
            replay=max(replay,close(part.loc[use,'pred_cb_'+route],pred))
            selected=design.loc[use]
            native=model.get_feature_importance(Pool(selected),type='ShapValues',shap_calc_type='Exact',thread_count=1,verbose=False)
            serror=max(serror,close(saved[use],native,TOL));close(native.sum(axis=1),pred,TOL)
        phi=np.column_stack([saved[:,[list(x).index(c) for c in members]].sum(axis=1) for members in groups.values()])
        serror=max(serror,close(table[list(groups)],phi,TOL),close(table.bias_term,saved[:,-1],TOL))
    return part,{'producer':'catboost','target':target,'year':year,'spec':'met_calendar49','status':'PASS','n_rows':len(part),'budgets':budgets,'replay_max_abs':replay,'SHAP_max_abs':serror}


def descriptors():
    result=[]
    for target in TARGETS:
        for year in YEARS:
            result.append(('main',MAIN/'逐外年'/str(year)/target,'完成校验.json'))
            result.append(('catboost',CB/'完成折'/target/str(year),'checkpoint.json'))
            for spec in ['history55','conditional56']:
                result.append(('background',BG/'逐外年'/str(year)/(target+'__'+spec),'完成校验.json'))
    return result


def references(data,ref,target):
    frame=ref.copy();frame['outer_year']=frame.custom_year
    persistence=science.build_persistence(data,frame,target)
    columns={'own_target_lag1_persistence':persistence.prediction.to_numpy()}
    v2=csv(science.V2/'OOF_双目标各规格逐站日预测.csv');assert_keys(v2,ref)
    for label,spec in [('weather','weather'),('history','weather_history')]:
        for family in ['XGB','Ridge']:columns[f'v2_{label}_{family}']=v2[f'pred_{target}__{spec}__{family}'].to_numpy()
    season=np.zeros(len(ref));local=np.zeros(len(ref))
    for year in YEARS:
        use=ref.custom_year.eq(year).to_numpy();train=data.Date.lt(period(year)[0]);test=data.custom_year.eq(year)
        season[use],local[use]=medians(data,target,train,test)
    columns['training_season_median'],columns['training_site_season_median']=season,local
    if target=='CPM':
        old=csv(science.OLD/'共同样本全部模型预测.csv');assert_keys(old,ref)
        for name,column in [('old_weather_hybrid','pred_new_weather__hybrid'),('old_weather_o3_hybrid','pred_new_weather_o3__hybrid'),('old_pollutant_history','pred_pollutant_history')]:columns[name]=old[column].to_numpy()
    return columns,persistence


def comparison_catalog(target,models):
    pairs=[]
    def add(base,new,information):
        if base not in models or new not in models:raise AssertionError('Required paired model absent.')
        pairs.append({'comparison':new+'__vs__'+base,'baseline_model':base,'comparison_model':new,'information':information})
    bases=['v2_history_XGB','v2_weather_Ridge','v2_history_Ridge','training_season_median','training_site_season_median','own_target_lag1_persistence']
    if target=='CPM':bases+=['old_weather_hybrid']
    for new in ['main_global','main_season_gate','catboost_global','catboost_season_gate']:
        for base in bases:add(base,new,'calendar49 weather development vs labeled older/reference inputs; old OOF already examined')
        add('main_trend_ridge',new,'20 time/site/calendar controls only; less information than49, not same-input Ridge')
    add('main_global','main_season_gate','same49 inputs; prespecified inner seasonal routes')
    add('catboost_global','catboost_season_gate','same49 inputs; prespecified inner seasonal routes')
    add('main_global','catboost_global','same49 inputs, separate finite tuning protocols')
    add('main_season_gate','catboost_season_gate','same49 inputs, separate finite tuning protocols')
    add('main_xgb_expanding','catboost_global','same49 inputs, all earlier rows, unit weights,6 tree configurations each; native tree structure and round budgets differ')
    for name in ['direct','hybrid','xgb_expanding','trend_ridge','tail_selected','tail_factor2']:
        add('main_global','main_'+name,'prespecified family/tail comparator; trend Ridge has20 controls only')
    for spec in ['history55','conditional56']:
        for route in ['global','season_gate']:
            new=spec+'_'+route
            for base in ['main_'+route,'training_site_season_median','own_target_lag1_persistence']:
                add(base,new,'richer observed-pollution information; not pure weather improvement')
    add('history55_global','conditional56_global','same-day other pollutant added; conditional association')
    add('history55_season_gate','conditional56_season_gate','same-day other pollutant added; conditional association')
    return pd.DataFrame(pairs)


def final_scores(data,ref,parts,audits,bindings,started):
    cuts=thresholds(data);score_tables=[];ci_tables=[];block_tables=[];catalogs=[];wide_tables=[];persistence_tables=[]
    for target in TARGETS:
        frame=ref.copy();frame['outer_year']=frame.custom_year
        columns,persistence=references(data,ref,target);persistence_tables.append(persistence)
        for producer,spec,strategies,prefix in [('main','met_calendar49',STRATEGIES,'main'),('catboost','met_calendar49',['global','season_gate'],'catboost'),('background','history55',['global','season_gate'],'history55'),('background','conditional56',['global','season_gate'],'conditional56')]:
            selected=[p for (kind,tar,sp,year),p in parts.items() if kind==producer and tar==target and sp==spec]
            p=pd.concat(selected,ignore_index=True).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
            assert_keys(p,ref)
            for strategy in strategies:columns[prefix+'_'+strategy]=p['pred_'+('cb_' if producer=='catboost' else '')+strategy].to_numpy()
        frame=frame.merge(cuts[cuts.target.eq(target)].drop(columns='target'),on='outer_year',validate='many_to_one')
        for model,pred in columns.items():
            frame[model]=pred
            score_tables.append(science.score_model(frame,target,model,pred,persistence.lag1_available.to_numpy()))
        catalog=comparison_catalog(target,columns);catalog['target']=target;catalogs.append(catalog)
        column_names={k:k for k in columns}
        for days in [14,7,28]:
            for subset in ['all','training_P90']:
                contexts=[('pooled','ALL')]+[('season',s) for s in SEASONS]
                if days==14 and subset=='all':contexts += [('annual',str(y)) for y in YEARS]
                for scope,group in contexts:
                    ci,blocks=science.paired_context_ci(frame,target,column_names,catalog,days,scope,group,subset)
                    ci_tables.append(ci)
                    # Retain one complete block universe per target/day/subset; all contextual CIs use its subsets.
                    if scope=='pooled':
                        blocks['target']=target;blocks['block_days']=days;blocks['subset']=subset;block_tables.append(blocks)
        wide=frame[[*KEYS,'outer_year','custom_year','get_season','Regime_code',target,*columns]].copy()
        wide['target']=target;wide_tables.append(wide)
    outputs={'独立OOF评分_v3.csv':pd.concat(score_tables,ignore_index=True),
             '日期块配对CI_v3.csv':pd.concat(ci_tables,ignore_index=True),
             '配对比较目录_v3.csv':pd.concat(catalogs,ignore_index=True),
             '日历日期块损失与支持_v3.csv':pd.concat(block_tables,ignore_index=True),
             '训练分位阈值_v3.csv':cuts,'历史lag1参照与源行_v3.csv':pd.concat(persistence_tables,ignore_index=True),
             '已核同键全部预测_v3.csv':pd.concat(wide_tables,ignore_index=True),
             '56模型独立审核_v3.csv':pd.DataFrame(audits)}
    for name,table in outputs.items():save_csv(table,OUT/name)
    # Every sealed artifact is rehashed at the end; audit never writes producer outputs.
    for kind,folder,checkpoint in descriptors():
        validate_seal(folder,folder/checkpoint,sha(CB/'CatBoost实验协议.json') if kind=='catboost' else read_json((MAIN if kind=='main' else BG)/'运行协议.json')['signature'],kind=='catboost')
    freeze_bindings()
    meta={'status':'complete','source_rows':len(data),'OOF_keys_each_target':len(ref),'warmup_rows_without_fake_OOF':len(data)-len(ref),
          'completion_counts':{k:sum(a['producer']==k for a in audits) for k in ['main','catboost','background']},
          'evaluator_sha256':sha(__file__),'scientific_protocol_sha256':sha(OUT/'评价科学协议.json'),
          'producer_bindings_sha256':sha(OUT/'生产结果接口绑定.json'),
          'all56_hash_key_chronology_inner_native_model_component_audits_PASS':True,
          'Ridge_scope':'main_trend_ridge20 controls; v2 weather26 and history35 Ridge; no new same49 Ridge was prespecified or fitted',
          'tail_weighted_inner_native_replay_limit':'The producer saves weighted-inner scores, not those two inner weighted models; adoption arithmetic/thresholds and all final factor2 outer models independently checked.',
          'predictions_clipped':False,'P90_empty_context_blocks_retained':True,'bootstrap_draws':2000,
          'bootstrap_days':[14,7,28],'paired_CI':'unadjusted fixed-OOF descriptive percentile, not refit uncertainty',
          'richer_information_separate':True,'new_blind_test':False,'mechanism_claim':False,
          'score_rows':len(outputs['独立OOF评分_v3.csv']),'CI_rows':len(outputs['日期块配对CI_v3.csv']),
          'output_sha256':{name:sha(OUT/name) for name in outputs},'elapsed_seconds':perf_counter()-started}
    meta['execution_revision'] = execution_revision()
    save_json(meta,OUT/'独立评价计算元数据_v3.json')
    report=['本轮56个完成单元均已通过独立数值审核；下表为固定24,974条共同OOF键的描述评分。',
            '本轮是在既有年度结果上继续开发，日期块区间以固定OOF预测为条件。背景55/56列使用更丰富污染信息，单独列出。',
            'main_trend_ridge只有20个时间/站点/日历控制；本轮未新增同49列Ridge。v2 Ridge使用26/35列。', '']
    scores=outputs['独立OOF评分_v3.csv'];cis=outputs['日期块配对CI_v3.csv']
    for target in TARGETS:
        report += [target+'：全年原始预测评分','', '| 模型 | RMSE | MAE | R² | 偏差 |','|---|---:|---:|---:|---:|']
        pooled=scores[scores.target.eq(target)&scores.scope.eq('pooled')&scores.subset.eq('all')]
        for row in pooled.itertuples(index=False):
            report.append(f'| {row.model} | {row.RMSE:.3f} | {row.MAE:.3f} | {row.R2:.3f} | {row.bias:+.3f} |')
        report += ['','春夏季相对v2_history_XGB的14日日期块RMSE改善；正数表示误差减少。',
                   '', '| 模型/季节/子集 | 改善 | 95%区间 | 支持 |','|---|---:|---|---|']
        selected=cis[cis.target.eq(target)&cis.scope.eq('season')&cis['group'].isin(['春季','夏季'])&cis.baseline_model.eq('v2_history_XGB')&cis.metric.eq('RMSE')&cis.block_days.eq(14)]
        for row in selected.itertuples(index=False):
            report.append(f'| {row.comparison_model}/{row.group}/{row.subset} | {row.gain_baseline_minus_comparison:+.3f} | [{row.gain_lo95:+.3f}, {row.gain_hi95:+.3f}] | {row.CI_supported} |')
        report.append('')
    report += ['主日期块14日，敏感性7/28日，各2,000次；按研究年×季节分层，同日全站共块，P90子集保留空尾部块。',
               '加权tail的内层原生模型未保存：独立检查保存分数、采用算术、训练P90日期与全部外层加权模型，不宣称已重放内层加权模型。',
               '此报告只提供评分和数值审核，不授予最终科学验收gate，不作机制归因。']
    (OUT/'科学评分摘要_v3.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('INDEPENDENT_V3_FINAL_COMPLETE',len(ref),len(audits),flush=True)


def run(partial=False):
    execution_revision()
    started=perf_counter();protocols,bindings=freeze_bindings();main,cb,bg=protocols
    data,x,bx,ref,history=rebuild_features(main,cb,bg)
    save_csv(history,OUT/'特征独立日历审计_v3.csv')
    completed=[d for d in descriptors() if (d[1]/d[2]).exists()]
    counts={kind:sum(d[0]==kind for d in completed) for kind in ['main','catboost','background']}
    if not partial and counts!={'main':14,'catboost':14,'background':28}:
        raise RuntimeError('Final evaluation waits for all56 sealed folds: '+str(counts))
    audits=[];parts={};cache_dir=OUT/'已完成单元审核缓存_v3_bulk';cache_dir.mkdir(exist_ok=True)
    legacy_cache_dir=OUT/'已完成单元审核缓存_v3'
    for kind,folder,checkpoint in completed:
        cache_key=kind+'__'+str(folder.relative_to({'main':MAIN,'catboost':CB,'background':BG}[kind])).replace('\\','__')
        cache=cache_dir/(cache_key+'.json')
        current={'evaluator_sha256':sha(__file__),'checkpoint_sha256':sha(folder/checkpoint),'producer_bindings_sha256':sha(OUT/'生产结果接口绑定.json')}
        legacy_cache=legacy_cache_dir/(cache_key+'.json')
        legacy_fingerprints={**current,'evaluator_sha256':LEGACY_EVALUATOR_SHA}
        matched_cache=None
        if cache.exists() and read_json(cache).get('fingerprints')==current:
            matched_cache=cache
        elif legacy_cache.exists() and read_json(legacy_cache).get('fingerprints')==legacy_fingerprints:
            matched_cache=legacy_cache
            LEGACY_CACHE_REUSED[cache_key]={'path':str(legacy_cache),'sha256':sha(legacy_cache),
                'evaluator_sha256':LEGACY_EVALUATOR_SHA,
                'checkpoint_sha256':current['checkpoint_sha256'],
                'producer_bindings_sha256':current['producer_bindings_sha256']}
        if matched_cache is not None:
            evidence=read_json(matched_cache)['evidence']
            validate_seal(folder,folder/checkpoint,sha(CB/'CatBoost实验协议.json') if kind=='catboost' else (main if kind=='main' else bg)['signature'],kind=='catboost')
            part=csv(folder/('OOF逐站日预测.csv' if kind=='catboost' else 'OOF预测.csv'))
        else:
            if kind=='main':part,evidence=audit_main(folder,main,data,x)
            elif kind=='catboost':part,evidence=audit_catboost(folder,cb,data,x)
            else:part,evidence=audit_background(folder,bg,data,bx)
            save_json({'fingerprints':current,'evidence':evidence},cache)
        parts[(kind,evidence['target'],evidence['spec'],evidence['year'])]=part;audits.append(evidence)
        print('INDEPENDENT_V3_AUDIT_PASS',kind,evidence['year'],evidence['target'],evidence['spec'],flush=True)
    status={'status':'partial_audit' if partial else 'audits_complete','completion_counts':counts,'audits':audits,
            'all_completed_audited_PASS':True,'evaluator_sha256':sha(__file__),'source_sha256':sha(SOURCE),
            'no_final_scores_before_all56':True,'elapsed_seconds':perf_counter()-started}
    status['execution_revision'] = execution_revision()
    save_json(status,OUT/'进行中已完成模型独立审核_v3.json')
    if not partial:final_scores(data,ref,parts,audits,bindings,started)
    else:print('INDEPENDENT_V3_PARTIAL_COMPLETE',counts,flush=True)


def watch_complete(seconds=60):
    """Current-task watcher, never launches or touches any producer process."""
    state_path=OUT/'独立评价运行状态_v3.json';last=None
    while True:
        completed=[d for d in descriptors() if (d[1]/d[2]).exists()]
        snapshot=tuple((kind,str(folder),sha(folder/checkpoint)) for kind,folder,checkpoint in completed)
        if snapshot!=last:
            counts={kind:sum(d[0]==kind for d in completed) for kind in ['main','catboost','background']}
            save_json({'process_id':os.getpid(),'status':'auditing_completed_checkpoints','counts':counts,
                       'training_fits_performed':0,'evaluator_sha256':sha(__file__)},state_path)
            try:
                run(partial=len(completed)!=56)
            except Exception as error:
                save_json({'process_id':os.getpid(),'status':'audit_failed','counts':counts,
                           'error':str(error),'traceback':traceback.format_exc(),'training_fits_performed':0},state_path)
                raise
            last=snapshot
            if len(completed)==56:
                save_json({'process_id':os.getpid(),'status':'complete','counts':counts,
                           'metadata_path':str(OUT/'独立评价计算元数据_v3.json'),'training_fits_performed':0},state_path)
                return
            save_json({'process_id':os.getpid(),'status':'waiting_for_remaining_checkpoints','counts':counts,
                       'training_fits_performed':0,'evaluator_sha256':sha(__file__)},state_path)
        time.sleep(max(5,seconds))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial-audit',action='store_true')
    parser.add_argument('--watch-complete',action='store_true')
    parser.add_argument('--poll-seconds',type=int,default=60)
    args=parser.parse_args()
    if args.watch_complete:watch_complete(args.poll_seconds)
    else:run(args.partial_audit)
