"""Precompute one uniquely staged outer year without changing the main script.

Only a fully written, hashed year folder is promoted by an atomic same-volume
rename.  If the main process has started that year, promotion fails closed and
the worker keeps its isolated results; it never overwrites official year data.
"""

import argparse
import hashlib
import json
import os
from time import perf_counter

import improve_changsha_models as m


def run(year, threads=4, attempt=1):
    if year != 2023:
        raise ValueError('Only the additional reserved outer year 2023 is allowed.')
    started = perf_counter()
    out = m.OUT.resolve()
    protocol = json.loads((out / '运行协议.json').read_text(encoding='utf-8'))
    config = m.protocol(m.SOURCE, threads)
    signature = hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    if signature != protocol['protocol_signature']:
        raise ValueError('Worker and main fixed protocols differ.')
    target = (out / '逐外年' / str(year)).resolve()
    folder = (out / '并行预计算' / f'{year}_attempt{attempt}').resolve()
    if not target.is_relative_to(out) or not folder.is_relative_to(out):
        raise ValueError('The checked staging/target paths must remain inside this output directory.')
    if target.exists():
        raise FileExistsError('The main process has already reserved the official outer-year directory.')
    folder.mkdir(parents=True, exist_ok=False)
    data = m.load_records(m.SOURCE)
    features, specs, _ = m.design_matrix(data)
    trend = m.trend_features(features)
    residual_specs = {info: [c for c in specs[info] if c not in ['elapsed_years', 'doy_sin', 'doy_cos']
                             and not c.startswith('site_')] for info in m.PRIMARY}
    counts = {'xgb_train_calls': 0, 'ridge_train_calls': 0, 'logical_inner_evaluations': 0}
    shared_ridge_cache, all_summaries = {}, {}
    print('PARALLEL_WORKER_START', year, folder, signature, flush=True)
    for info in m.INFOSETS:
        summaries, _ = m.tune_infoset(info, year, data, features, trend, specs, residual_specs,
                                      folder, threads, counts, shared_ridge_cache)
        all_summaries[info] = summaries
    start, stop = m.period(year)
    testing = data.Date.ge(start) & data.Date.lt(stop)
    part = data.loc[testing, m.RECORDS].reset_index(drop=True)
    part['outer_year'] = year
    part['prediction_status'] = 'revised_strict_nested_time_OOF'
    fitted_pipelines, outer_ridge_cache = [], {}
    for info in m.INFOSETS:
        summaries = all_summaries[info]
        selected = min(summaries, key=lambda r: (r['inner_mean_RMSE'], r['candidate_order']))
        families = ['xgb', 'ridge', 'hybrid'] if info in m.PRIMARY else ['xgb']
        for family in families:
            winner = min((r for r in summaries if r['family'] == family),
                         key=lambda r: (r['inner_mean_RMSE'], r['candidate_order']))
            prediction, base, residual, metadata = m.outer_fit(
                winner, data, features, trend, specs, residual_specs, info, year,
                folder, threads, counts, outer_ridge_cache)
            metadata['selected_overall_inside_inner'] = winner['candidate_id'] == selected['candidate_id']
            fitted_pipelines.append(metadata)
            if info in m.PRIMARY:
                part['pred_' + info + '__' + family] = prediction
                if family == 'hybrid':
                    part['pred_' + info + '__hybrid_base'] = base
                    part['pred_' + info + '__hybrid_residual'] = residual
                    m.np.testing.assert_allclose(base + residual, prediction, rtol=0, atol=1e-12)
            if winner['candidate_id'] == selected['candidate_id']:
                part['pred_' + info] = prediction
                part['selected_family_' + info] = family
                part['selected_candidate_' + info] = winner['candidate_id']
        print('PARALLEL_OUTER_SELECTED', year, info, selected['candidate_id'], selected['family'],
              selected['policy'], selected['selected_rounds'], flush=True)
    training = data.Date.lt(start)
    season_median = data.loc[training].groupby('get_season').CPM.median()
    part['pred_season_median'] = part.get_season.map(season_median)
    if part.filter(like='pred_').isna().any().any():
        raise AssertionError('A family or selected prediction is missing.')
    reference = m.pd.read_csv(m.OLD, parse_dates=['Date'])
    reference = reference.loc[reference.outer_year.eq(year), m.KEYS].reset_index(drop=True)
    m.pd.testing.assert_frame_equal(part[m.KEYS], reference)
    m.write_csv(part, folder / '年度OOF预测.csv')
    m.save_json(fitted_pipelines, folder / '外层已拟合管线.json')
    artifacts = ['年度OOF预测.csv', '外层已拟合管线.json']
    artifacts += [f'{info}_{suffix}' for info in m.INFOSETS for suffix in
                  ['内层候选汇总.csv', '内层拟合审计.csv', '内层完整学习曲线.csv.gz']]
    m.save_json({'protocol_signature': signature, 'outer_year': year, 'records': len(part),
                 'counts': counts, 'elapsed_seconds': perf_counter() - started,
                 'worker_script_sha256': m.sha256(__file__),
                 'artifact_sha256': {filename: m.sha256(folder / filename) for filename in artifacts}},
                folder / '完成校验.json')
    # os.rename on Windows cannot overwrite an existing target directory.  This
    # is the atomic ownership gate even if target creation races this operation.
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(folder, target)
        print('PARALLEL_PROMOTED_COMPLETE_YEAR', year, target, counts,
              f'seconds={perf_counter()-started:.1f}', flush=True)
    except FileExistsError:
        print('PARALLEL_KEPT_STAGING_MAIN_ALREADY_STARTED', year, folder, flush=True)
    return part


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    run(args.year, args.threads, args.attempt)
