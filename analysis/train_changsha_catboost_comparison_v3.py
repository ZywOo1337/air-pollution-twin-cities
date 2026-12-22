"""Frozen, weather-only CatBoost comparison with strictly earlier-year tuning.

Independent direct-RMSE algorithm baseline. No outer outcome selects a route,
candidate, round, feature, sample, or algorithm. All source station days remain.
"""

import argparse
import hashlib
import inspect
import itertools
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '1')

# Import the established scientific runtime before the isolated extra library.
from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS
sys.path.insert(0, str(ROOT / '.optimization_libs_20261112'))
import catboost
from catboost import CatBoostRegressor, Pool
import numpy as np
import pandas as pd

from validate_changsha_models_extended import period, metrics
from train_changsha_weather_optimization_v3 import prepare


OUT = ROOT / 'outputs/changsha_optimization_20261112/CatBoost对照'
YEARS = list(range(2018, 2025))
TARGETS = ['CPM', 'CO3']
SCOPES = ['global', *SEASONS]
KEYS = ['source_excel_row', 'Site', 'Date']
GRID = [{'candidate': i + 1, 'depth': d, 'l2_leaf_reg': l2}
        for i, (d, l2) in enumerate(itertools.product([4, 6, 8], [3., 10.]))]
SEED = 20261111
THREADS = 2
FIRST_ROUNDS = 1600
EXTENDED_ROUNDS = 3200
BOUNDARY_FRAC = .95
SHAP_BATCH = 4096


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native(value):
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)): return str(value)
    raise TypeError(type(value).__name__)


def json_write(obj, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=native), encoding='utf-8')
    temp.replace(path)


def csv_write(frame, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(temp, index=False, encoding='utf-8-sig', float_format='%.17g')
    temp.replace(path)


def read_csv(path):
    frame = pd.read_csv(path, float_precision='round_trip')
    if 'Date' in frame: frame['Date'] = pd.to_datetime(frame.Date)
    return frame


def params(candidate, rounds):
    return {'iterations': int(rounds), 'depth': int(candidate['depth']),
            'l2_leaf_reg': float(candidate['l2_leaf_reg']), 'learning_rate': .05,
            'loss_function': 'RMSE', 'eval_metric': 'RMSE', 'random_seed': SEED,
            'task_type': 'CPU', 'thread_count': THREADS, 'nan_mode': 'Min',
            'boosting_type': 'Plain', 'grow_policy': 'SymmetricTree',
            'use_best_model': False, 'metric_period': 1, 'allow_writing_files': False,
            'verbose': False}


def setup():
    data, features, config, audit, reference = prepare()
    columns = list(features.columns)
    if len(columns) != 49 or any(v in columns for v in ['CPM', 'CO3', 'CCO', 'CNO2', 'CSO2']):
        raise AssertionError('The independent comparison requires precisely 49 weather/calendar/control columns.')
    if any('hist_CPM' in c or 'hist_CO3' in c for c in columns):
        raise AssertionError('Historical pollution must not enter weather-only comparison.')
    if np.isinf(features.to_numpy()).any(): raise AssertionError('Infinity in common features.')
    if len(data) != 35646 or len(reference) != 24974: raise AssertionError('Source cardinality changed.')
    settings = {}
    for target in TARGETS:
        found = [v for v in config.values() if v['target'] == target]
        if len(found) != 1: raise AssertionError('Expected one common feature definition per target.')
        setting = found[0]
        if setting['features'] != columns: raise AssertionError('Column order must match shared X49.')
        if len(setting['groups']) != 26: raise AssertionError('Expected signed 26-group mapping.')
        flat = [c for group in setting['groups'].values() for c in group]
        if sorted(flat) != sorted(columns) or len(flat) != len(set(flat)):
            raise AssertionError('Every feature must belong to one and only one physical/control group.')
        settings[target] = setting
    expected = data.custom_year.between(2018, 2024)
    pd.testing.assert_frame_equal(data.loc[expected, KEYS].reset_index(drop=True), reference[KEYS])
    return data, features, settings, audit, reference


def make_protocol(data, features, settings):
    helper_paths = ['model_changsha_pm25_ozone.py', 'test_changsha_history_features.py',
                    'validate_changsha_models_extended.py', 'train_changsha_dual_targets_v2.py']
    return {'version': 'catboost-weather-calendar49-direct-comparison-v3-20261112',
            'source': str(SOURCE), 'source_sha256': sha(SOURCE), 'source_records': 35646,
            'OOF_records_per_target': 24974, 'targets': TARGETS,
            'settings': settings, 'features': list(features.columns),
            'feature_matrix_sha256': hashlib.sha256(pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()).hexdigest(),
            'prepare_function_source_sha256': hashlib.sha256(inspect.getsource(prepare).encode()).hexdigest(),
            'shared_prepare_module': str(Path(inspect.getfile(prepare)).resolve()),
            'shared_prepare_module_sha256': sha(inspect.getfile(prepare)),
            'official_CNY_dates_sha256': sha(ROOT/'outputs/changsha_optimization_20261112/春节日期_2015至2025_官方核对.csv'),
            'helper_sha256': {name: sha(ROOT / 'analysis' / name) for name in helper_paths},
            'comparison_script_sha256': sha(__file__), 'catboost_version': catboost.__version__,
            'numpy_version': np.__version__, 'pandas_version': pd.__version__,
            'catboost_package': str(Path(catboost.__file__).resolve()),
            'all_source_sites_kept_without_averaging': True,
            'forbidden_inputs': 'All current/past pollutants, Kmeans/regime labels; no deletion selected by model errors.',
            'missing_inputs': 'Shared float32 X49 unchanged, historical missing values stay NaN; CatBoost native nan_mode=Min. No whole-data imputation.',
            'calendar_control_scope': 'Official pre-known Chinese New Year phase and weekday are non-weather controls, identical shared features; not measured firework emissions or causal identification.',
            'year_definition': 'March1 inclusive to next March1 exclusive',
            'outer_years': YEARS, 'inner_years': 'outer_year-2, outer_year-1',
            'all_training': 'All station-day records strictly before each inner/outer start, unit sample weights, all seasons.',
            'grid': GRID, 'fixed_parameters': params(GRID[0], FIRST_ROUNDS),
            'selection': 'For each of global/spring/summer/autumn/winter, per candidate choose one round minimizing arithmetic mean of its two inner-year RMSE curves; then smallest mean, stable candidate/earliest-round tie order.',
            'season_gate': 'Each test row uses its calendar season preselected candidate+round. Models train on all earlier seasons; no class or season-only training.',
            'initial_rounds': FIRST_ROUNDS, 'extension_rounds': EXTENDED_ROUNDS,
            'extension': 'If any first-stage winning global/season common optimum is >=1520, refit all six candidates and both inner years to3200 once. Final winners within final5% are flagged unresolved, never silently discarded.',
            'curve_source': 'CPU native five eval_sets: pooled, spring, summer, autumn, winter; metric_period1, use_best_modelFalse, no early stopping.',
            'base_inner_fits': 168, 'additional_fits_per_extended_target_outer': 12,
            'outer_fits': 'At most5 per target/outer; exact duplicate candidate+round routes share a fitted model.',
            'native_model_outputs': 'Raw concentrations, no truncation/calibration; nonpositive counts retained.',
            'SHAP': 'Native get_feature_importance(type=ShapValues,shap_calc_type=Exact), reference_dataNone; all49signed contributions+bias saved, group26signed sum before abs, no sampling.',
            'SHAP_batch_rows': SHAP_BATCH, 'SHAP_sum_atol': .003,
            'CPU_threads_per_model': THREADS, 'maximum_workers': 1,
            'outer_no_selection': True, 'post_hoc_repeated_annual_backtest_not_new_blind_test': True,
            'hourly_aggregation_and_native_units_pending': True,
            'official_sources': [
                'https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_fit',
                'https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_eval-metrics',
                'https://catboost.ai/docs/en/concepts/python-reference_catboostregressor_staged_predict',
                'https://github.com/catboost/catboost/blob/master/RELEASE.md'],
            }


def assert_protocol(protocol):
    path = OUT / 'CatBoost实验协议.json'
    if not path.exists(): raise RuntimeError('Run --protocol-only first; no fits before frozen protocol.')
    old = json.loads(path.read_text(encoding='utf-8'))
    if old != protocol: raise ValueError('Frozen comparison protocol/code/features changed; do not resume.')
    return sha(path)


def pools(data, features, target, inner_year):
    start, end = period(inner_year)
    train = data.Date.lt(start)
    valid = data.Date.ge(start) & data.Date.lt(end)
    if data.loc[train, 'Date'].max() >= data.loc[valid, 'Date'].min(): raise AssertionError('Inner date leakage.')
    masks = [valid, *[valid & data.get_season.eq(s) for s in SEASONS]]
    if any(not m.any() for m in masks): raise AssertionError('Empty required inner season.')
    train_pool = Pool(features.loc[train], label=data.loc[train, target].to_numpy(dtype=float))
    valid_pools = [Pool(features.loc[m], label=data.loc[m, target].to_numpy(dtype=float)) for m in masks]
    return train, masks, train_pool, valid_pools


def inner_fit(data, features, target, outer_year, inner_year, candidate, rounds, signature, context):
    folder = OUT / '内层缓存' / target / str(outer_year) / str(rounds) / f'C{candidate["candidate"]}' / str(inner_year)
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / 'inner_checkpoint.json'
    if done.exists():
        info = json.loads(done.read_text(encoding='utf-8'))
        if info['protocol_sha256'] != signature: raise AssertionError('Stale inner cache signature.')
        for n, h in info['output_sha256'].items():
            if sha(folder/n) != h: raise AssertionError(f'Inner artifact changed: {folder/n}')
        return read_csv(folder/'逐轮RMSE.csv'), info
    train, masks, train_pool, valid_pools = context
    started = perf_counter()
    model = CatBoostRegressor(**params(candidate, rounds))
    model.fit(train_pool, eval_set=valid_pools)
    if model.tree_count_ != rounds: raise AssertionError('CatBoost silently shortened requested training budget.')
    native_curves = model.get_evals_result()
    curves = pd.DataFrame({'round': np.arange(1, rounds + 1),
                           'training_RMSE': native_curves['learn']['RMSE']})
    max_replay = 0.
    for j, (scope, mask, pool) in enumerate(zip(SCOPES, masks, valid_pools)):
        curve = np.asarray(native_curves[f'validation_{j}']['RMSE'], dtype=float)
        if len(curve) != rounds or not np.isfinite(curve).all(): raise AssertionError('Incomplete inner curve.')
        curves[f'{scope}_RMSE'] = curve
        # Independently replay first, midpoint, final and this scope's best round.
        for n in sorted(set([1, rounds//2, rounds, int(curve.argmin())+1])):
            pred = model.predict(pool, ntree_end=n, prediction_type='RawFormulaVal', thread_count=THREADS)
            actual = metrics(data.loc[mask, target], pred)['RMSE']
            delta = abs(actual - curve[n-1]); max_replay = max(max_replay, delta)
            if delta > .0001: raise AssertionError('Native curve differs from raw-target replay RMSE.')
    model.save_model(str(folder/'model.cbm'))
    csv_write(curves, folder/'逐轮RMSE.csv')
    info = {'protocol_sha256': signature, 'target': target, 'outer_year': outer_year,
            'inner_year': inner_year, 'candidate': candidate, 'rounds': rounds,
            'n_train': int(train.sum()), 'train_first': data.loc[train, 'Date'].min(),
            'train_last': data.loc[train, 'Date'].max(),
            'validation_first': data.loc[masks[0], 'Date'].min(),
            'validation_last': data.loc[masks[0], 'Date'].max(),
            'n_validation_by_scope': {s: int(m.sum()) for s,m in zip(SCOPES,masks)},
            'all_resolved_parameters': model.get_all_params(), 'curve_replay_max_absolute_error': max_replay,
            'elapsed_seconds': perf_counter()-started,
            'output_sha256': {n: sha(folder/n) for n in ['model.cbm','逐轮RMSE.csv']}}
    json_write(info, done)
    print(f'CB_INNER_DONE {target} outer{outer_year} inner{inner_year} C{candidate["candidate"]} n{rounds} seconds={info["elapsed_seconds"]:.1f}', flush=True)
    return curves, info


def choose(data, features, target, year, signature):
    contexts = {y: pools(data, features, target, y) for y in [year-2,year-1]}
    stage_info = []
    all_summaries = []
    counts = []
    for rounds in [FIRST_ROUNDS, EXTENDED_ROUNDS]:
        winners = {}
        for candidate in GRID:
            pair = []
            for inner_year in [year-2, year-1]:
                curve, info = inner_fit(data, features, target, year, inner_year, candidate, rounds,
                                        signature, contexts[inner_year])
                pair.append(curve); counts.append(info)
            for scope in SCOPES:
                joint = (pair[0][f'{scope}_RMSE'].to_numpy() + pair[1][f'{scope}_RMSE'].to_numpy())/2
                best = int(joint.argmin())
                row = {'target': target, 'outer_year': year, 'stage_rounds': rounds,
                       'scope': scope, **candidate, 'selected_round': best+1,
                       'joint_inner_RMSE': float(joint[best]),
                       'inner_first_year': year-2, 'inner_first_RMSE': float(pair[0].loc[best,f'{scope}_RMSE']),
                       'inner_second_year': year-1, 'inner_second_RMSE': float(pair[1].loc[best,f'{scope}_RMSE']),
                       'budget_unresolved': best+1 >= int(rounds*BOUNDARY_FRAC)}
                all_summaries.append(row)
                if scope not in winners or row['joint_inner_RMSE'] < winners[scope]['joint_inner_RMSE']:
                    winners[scope] = row
        triggered = any(v['budget_unresolved'] for v in winners.values())
        stage_info.append({'budget': rounds, 'any_winning_route_near_limit': triggered,
                           'winners': winners})
        if rounds == EXTENDED_ROUNDS or not triggered: break
    return winners, all_summaries, counts, stage_info


def exact_shap(model, features):
    values = []
    for start in range(0,len(features),SHAP_BATCH):
        part = features.iloc[start:start+SHAP_BATCH]
        value = model.get_feature_importance(Pool(part), type='ShapValues', shap_calc_type='Exact',
                                             thread_count=THREADS, verbose=False)
        values.append(np.asarray(value,dtype=float))
    result = np.vstack(values)
    if result.shape != (len(features),len(features.columns)+1) or not np.isfinite(result).all(): raise AssertionError('Bad exact SHAP output.')
    return result


def complete_fold(data, features, settings, target, year, signature):
    final = OUT / '完成折' / target / str(year)
    if (final/'checkpoint.json').exists():
        checkpoint = json.loads((final/'checkpoint.json').read_text(encoding='utf-8'))
        if checkpoint['protocol_sha256'] != signature: raise AssertionError('Stale completed fold.')
        for n,h in checkpoint['output_sha256'].items():
            if sha(final/n) != h: raise AssertionError(f'Completed fold artifact changed: {final/n}')
        print(f'CB_FOLD_RESUME {target} {year}',flush=True)
        return
    if final.exists(): raise RuntimeError('Final folder without valid checkpoint; fail closed.')
    started = perf_counter()
    winners, summaries, inner_info, stages = choose(data,features,target,year,signature)
    start,end = period(year)
    train = data.Date.lt(start); test = data.Date.ge(start)&data.Date.lt(end)
    if data.loc[train,'Date'].max() >= data.loc[test,'Date'].min(): raise AssertionError('Outer date leakage.')
    part = data.loc[test].reset_index(drop=True)
    x = features.loc[test].reset_index(drop=True)
    folder = OUT / '外层暂存' / target / str(year)
    folder.mkdir(parents=True,exist_ok=True)
    csv_write(pd.DataFrame(summaries),folder/'内层各路线共同轮数候选.csv')
    json_write({'target':target,'outer_year':year,'stages':stages,'final_winners':winners},folder/'路线选择.json')
    routes = {}
    for scope,row in winners.items():
        key = f'C{row["candidate"]}_R{row["selected_round"]}'
        routes.setdefault(key,[]).append(scope)
    predictions = {}; contributions = {}; models_info = []
    train_pool = Pool(features.loc[train],label=data.loc[train,target].to_numpy(dtype=float))
    test_pool = Pool(x)
    for model_id, scopes in routes.items():
        row = winners[scopes[0]]
        model = CatBoostRegressor(**params(row,row['selected_round']))
        fit_start = perf_counter(); model.fit(train_pool)
        if model.tree_count_ != row['selected_round']: raise AssertionError('Outer tree count changed.')
        pred = np.asarray(model.predict(test_pool,thread_count=THREADS),dtype=float)
        if not np.isfinite(pred).all(): raise AssertionError('Nonfinite outer native prediction.')
        model_path = folder/f'{model_id}.cbm'; model.save_model(str(model_path))
        reloaded = CatBoostRegressor(); reloaded.load_model(str(model_path))
        replay = np.asarray(reloaded.predict(test_pool,thread_count=THREADS),dtype=float)
        replay_gap = float(np.max(np.abs(replay-pred)))
        if replay_gap > 1e-9: raise AssertionError('Saved native model prediction replay mismatch.')
        need = np.ones(len(part),dtype=bool) if 'global' in scopes else part.get_season.isin(scopes).to_numpy()
        print(f'CB_OUTER_SHAP {target} {year} {model_id} n={int(need.sum())}',flush=True)
        values = exact_shap(model,x.loc[need])
        gap = float(np.max(np.abs(values.sum(axis=1)-pred[need])))
        if gap > .003: raise AssertionError('Exact native SHAP does not sum to raw prediction.')
        fill = np.full((len(part),len(features.columns)+1),np.nan); fill[need]=values
        predictions[model_id]=pred; contributions[model_id]=fill
        models_info.append({'model_id':model_id,'scopes':scopes,'candidate':row['candidate'],
                            'rounds':row['selected_round'],'all_resolved_parameters':model.get_all_params(),
                            'model_sha256':sha(model_path),'model_replay_max_absolute_error':replay_gap,
                            'exact_SHAP_max_additivity_error':gap,'SHAP_records':int(need.sum()),
                            'elapsed_fit_and_SHAP_seconds':perf_counter()-fit_start})
    global_key = f'C{winners["global"]["candidate"]}_R{winners["global"]["selected_round"]}'
    pred_global = predictions[global_key]; shap_global=contributions[global_key]
    pred_season = np.full(len(part),np.nan); shap_season=np.full((len(part),len(features.columns)+1),np.nan)
    selected_ids = np.full(len(part),'',dtype=object)
    for season in SEASONS:
        row=winners[season]; key=f'C{row["candidate"]}_R{row["selected_round"]}'
        mask=part.get_season.eq(season).to_numpy()
        pred_season[mask]=predictions[key][mask]; shap_season[mask]=contributions[key][mask]; selected_ids[mask]=key
    if not np.isfinite(shap_global).all() or not np.isfinite(shap_season).all(): raise AssertionError('Missing routed SHAP rows.')
    output=part[[*KEYS,'custom_year','get_season','Regime_code','CPM','CO3']].copy()
    output['outer_year']=year;output['target']=target;output['spec']=settings[target]['spec']
    output['target_value']=part[target].to_numpy(dtype=float)
    output['pred_cb_global']=pred_global;output['pred_cb_season_gate']=pred_season
    output['global_model_id']=global_key;output['season_model_id']=selected_ids
    csv_write(output,folder/'OOF逐站日预测.csv')
    np.savez_compressed(folder/'原生精确SHAP.npz',source_excel_row=part.source_excel_row.to_numpy(),
                        Site=part.Site.to_numpy(dtype=str),Date=part.Date.dt.strftime('%Y-%m-%d').to_numpy(dtype=str),
                        feature_names=np.asarray(features.columns,dtype=str),global_values=shap_global,
                        season_gate_values=shap_season)
    group_rows=[]
    for route,value,pred in [('global',shap_global,pred_global),('season_gate',shap_season,pred_season)]:
        grouped=output[[*KEYS,'outer_year','target','spec','target_value']].copy()
        grouped['route']=route; grouped['prediction']=pred; grouped['bias_term']=value[:,-1]
        for group,columns in settings[target]['groups'].items():
            grouped[group]=value[:,[features.columns.get_loc(c) for c in columns]].sum(axis=1)
        if np.max(np.abs(grouped[list(settings[target]['groups'])].sum(axis=1)+grouped.bias_term-pred))>.003:
            raise AssertionError('Grouped signed SHAP lost additivity.')
        group_rows.append(grouped)
    csv_write(pd.concat(group_rows,ignore_index=True),folder/'分组SHAP.csv')
    scores=[]
    for route,pred in [('global',pred_global),('season_gate',pred_season)]:
        scores.append({'target':target,'outer_year':year,'route':route,'n':len(part),
                       'nonpositive_count':int((pred<=0).sum()),**metrics(part[target],pred)})
    csv_write(pd.DataFrame(scores),folder/'外层描述指标.csv')
    artifacts={str(p.relative_to(folder)):sha(p) for p in folder.iterdir() if p.is_file() and p.name!='checkpoint.json'}
    checkpoint={'protocol_sha256':signature,'target':target,'outer_year':year,'n_train':int(train.sum()),
                'n_test':int(test.sum()),'train_first':data.loc[train,'Date'].min(),
                'train_last':data.loc[train,'Date'].max(),'test_first':part.Date.min(),'test_last':part.Date.max(),
                'n_inner_fits':len(inner_info),'n_outer_fits':len(models_info),'models':models_info,
                'stage_count':len(stages),'final_budget':stages[-1]['budget'],
                'budget_unresolved_routes':[s for s,r in winners.items() if r['budget_unresolved']],
                'route_choices':winners,'outer_selection_performed':False,
                'elapsed_seconds':perf_counter()-started,'output_sha256':artifacts}
    json_write(checkpoint,folder/'checkpoint.json')
    final.parent.mkdir(parents=True,exist_ok=True)
    os.rename(folder,final)
    print(f'CB_FOLD_DONE {target} {year} inner={len(inner_info)} outer={len(models_info)} seconds={checkpoint["elapsed_seconds"]:.1f}',flush=True)


def aggregate(data, features, settings, reference, signature):
    outputs=[]; scores=[]; checkpoints=[]; selections=[]
    for target in TARGETS:
        parts=[]
        for year in YEARS:
            folder=OUT/'完成折'/target/str(year); cp_path=folder/'checkpoint.json'
            if not cp_path.exists(): return False
            cp=json.loads(cp_path.read_text(encoding='utf-8'))
            if cp['protocol_sha256']!=signature:raise AssertionError('Invalid fold protocol.')
            for n,h in cp['output_sha256'].items():
                if sha(folder/n)!=h:raise AssertionError('Fold output hash mismatch.')
            parts.append(read_csv(folder/'OOF逐站日预测.csv'));checkpoints.append(cp)
            scores.append(read_csv(folder/'外层描述指标.csv'))
            for scope,choice in cp['route_choices'].items():selections.append(choice)
        pred=pd.concat(parts,ignore_index=True).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
        pd.testing.assert_frame_equal(pred[KEYS],reference[KEYS])
        if len(pred)!=24974 or pred.duplicated(KEYS).any():raise AssertionError('Incomplete OOF keys.')
        for col in ['pred_cb_global','pred_cb_season_gate']:
            if not np.isfinite(pred[col]).all():raise AssertionError('Incomplete finite predictions.')
        outputs.append(pred)
    complete=pd.concat(outputs,ignore_index=True)
    csv_write(complete,OUT/'CatBoost年度时间外OOF预测.csv')
    csv_write(pd.concat(scores,ignore_index=True),OUT/'CatBoost逐年描述指标.csv')
    csv_write(pd.DataFrame(selections),OUT/'CatBoost各年路线与共同轮数.csv')
    grouped=[]
    for target in TARGETS:
        for year in YEARS:grouped.append(read_csv(OUT/'完成折'/target/str(year)/'分组SHAP.csv'))
    csv_write(pd.concat(grouped,ignore_index=True),OUT/'CatBoost全部OOF分组SHAP.csv')
    artifact_names=['CatBoost年度时间外OOF预测.csv','CatBoost逐年描述指标.csv',
                    'CatBoost各年路线与共同轮数.csv','CatBoost全部OOF分组SHAP.csv']
    meta={'status':'complete','protocol_sha256':signature,'source_sha256':sha(SOURCE),
          'source_records':35646,'OOF_rows_per_target':24974,'OOF_rows_long':len(complete),
          'all_keys_and_target_intersection_complete':True,'targets':TARGETS,'routes':['global','season_gate'],
          'feature_columns':list(features.columns),'group_mappings':{t:s['groups'] for t,s in settings.items()},
          'completed_target_outer_folds':len(checkpoints),
          'actual_inner_fits':sum(c['n_inner_fits'] for c in checkpoints),
          'actual_outer_fits':sum(c['n_outer_fits'] for c in checkpoints),
          'extended_target_outer_folds':sum(c['stage_count']>1 for c in checkpoints),
          'nonpositive_counts':{t:{c:int(complete.loc[complete.target.eq(t),c].le(0).sum()) for c in ['pred_cb_global','pred_cb_season_gate']} for t in TARGETS},
          'max_exact_SHAP_additivity_error':max(v['exact_SHAP_max_additivity_error'] for c in checkpoints for v in c['models']),
          'max_saved_model_replay_error':max(v['model_replay_max_absolute_error'] for c in checkpoints for v in c['models']),
          'outer_selected_winner':False,'raw_predictions_retained':True,
          'output_sha256':{n:sha(OUT/n) for n in artifact_names},
          'fold_checkpoint_sha256':{f'{t}/{y}':sha(OUT/'完成折'/t/str(y)/'checkpoint.json') for t in TARGETS for y in YEARS}}
    json_write(meta,OUT/'CatBoost计算元数据.json')
    print('CB_ALL_COMPLETE',json.dumps({k:meta[k] for k in ['completed_target_outer_folds','actual_inner_fits','actual_outer_fits','max_exact_SHAP_additivity_error']},ensure_ascii=False),flush=True)
    return True


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--protocol-only',action='store_true')
    parser.add_argument('--targets',nargs='+',choices=TARGETS,default=TARGETS)
    parser.add_argument('--years',nargs='+',type=int,default=YEARS)
    parser.add_argument('--aggregate-only',action='store_true')
    args=parser.parse_args()
    if catboost.__version__!='1.2.10':raise AssertionError('Unexpected isolated CatBoost version.')
    if any(y not in YEARS for y in args.years):raise ValueError('Outside frozen outer years.')
    OUT.mkdir(parents=True,exist_ok=True)
    data,features,settings,audit,reference=setup()
    protocol=make_protocol(data,features,settings)
    if args.protocol_only:
        path=OUT/'CatBoost实验协议.json'
        if path.exists():assert_protocol(protocol)
        else:json_write(protocol,path)
        csv_write(audit,OUT/'共同天气特征日历审计.csv')
        print('CB_PROTOCOL_FROZEN',sha(path),'features',len(features.columns),'NaN',int(features.isna().sum().sum()),flush=True)
        return
    signature=assert_protocol(protocol)
    if not args.aggregate_only:
        for target in args.targets:
            for year in args.years:complete_fold(data,features,settings,target,year,signature)
    if not aggregate(data,features,settings,reference,signature):print('CB_PARTIAL_COMPLETE_waiting_other_folds',flush=True)


if __name__=='__main__':main()
