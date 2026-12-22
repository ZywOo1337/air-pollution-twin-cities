"""Refit Changsha weather-plus-ozone with stratified date-block resampling."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

from compute_changsha_shap_interactions import ATOL, assert_aligned, sha256
from model_changsha_pm25_ozone import (
    OUT as ORIGINAL, ROOT, SEASONS, SEED, TEST_START, design_matrix, load_records,
)

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs' / 'changsha_shap_threshold_bootstrap_20261107'
FEATURES = ['Day_RH', 'CO3', 'ws10', 'Day_BLH']
SHAP_LABELS = ['相对湿度', 'O₃', '近地面风速', '边界层高度']
BLOCK_DAYS = 14
REPEATS = 100
QA_STEP = 64


def stratified_blocks(train):
    month = train.get_season.map(dict(zip(SEASONS, [3, 6, 9, 12])))
    start = pd.to_datetime({'year': train.custom_year, 'month': month, 'day': 1})
    days = (train.Date - start).dt.days
    if days.isna().any() or days.lt(0).any():
        raise ValueError('Invalid dates in the research-year season strata')
    groups = train.assign(block=days // BLOCK_DAYS).groupby(
        ['custom_year', 'get_season'], sort=True
    )
    strata, catalog = [], []
    for (year, season), part in groups:
        blocks = []
        catalog_row = {'research_year': int(year), 'season': season, 'blocks': []}
        for block, rows in part.groupby('block', sort=True):
            blocks.append(rows.index.to_numpy(dtype=np.intp))
            calendar_start = start.loc[rows.index[0]] + pd.Timedelta(days=BLOCK_DAYS * block)
            catalog_row['blocks'].append({
                'block': int(block),
                'calendar_start': calendar_start.date().isoformat(),
                'first_observed_date': rows.Date.min().date().isoformat(),
                'last_observed_date': rows.Date.max().date().isoformat(),
                'observed_dates': int(rows.Date.nunique()),
                'rows': len(rows),
            })
        strata.append(blocks)
        catalog.append(catalog_row)
    return strata, catalog


def sample_rows(strata, seed):
    rng = np.random.default_rng(seed)
    draws = [rng.integers(len(blocks), size=len(blocks)).tolist() for blocks in strata]
    rows = np.concatenate([
        blocks[index] for blocks, selection in zip(strata, draws) for index in selection
    ])
    return rows, draws


def extract_shap(model, holdout, columns, batch_rows, threads):
    target_columns = [columns.index(name) for name in FEATURES]
    matrix_size = len(columns) + 1
    main = np.empty((len(holdout), len(FEATURES)), dtype=np.float32)
    total = np.empty_like(main)
    margin = np.empty(len(holdout), dtype=np.float32)
    errors = {
        'all_rows_matrix_sum_vs_margin': 0.,
        'sample_symmetry': 0.,
        'sample_row_sum_vs_pred_contribs': 0.,
        'sample_column_sum_vs_pred_contribs': 0.,
    }
    n_qa = 0
    for start in range(0, len(holdout), batch_rows):
        stop = min(start + batch_rows, len(holdout))
        matrix = xgb.DMatrix(holdout[start:stop], feature_names=columns, nthread=threads)
        raw = model.predict(
            matrix, pred_interactions=True, approx_contribs=False, strict_shape=True
        )
        if raw.shape != (stop - start, 1, matrix_size, matrix_size):
            raise ValueError(f'Unexpected interaction output shape {raw.shape}')
        values = raw[:, 0]
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite SHAP interaction matrix')
        main[start:stop] = values[:, target_columns, target_columns]
        total[start:stop] = values[:, target_columns, :].sum(axis=2, dtype=np.float64)
        margin[start:stop] = model.predict(matrix, output_margin=True)
        matrix_error = np.abs(values.sum(axis=(1, 2), dtype=np.float64) - margin[start:stop])
        errors['all_rows_matrix_sum_vs_margin'] = max(
            errors['all_rows_matrix_sum_vs_margin'], float(matrix_error.max())
        )

        qa = np.arange((-start) % QA_STEP, stop - start, QA_STEP, dtype=np.int32)
        if qa.size:
            sampled = values[qa]
            sampled_matrix = matrix.slice(qa)
            ordinary = model.predict(sampled_matrix, pred_contribs=True, approx_contribs=False)
            n_qa += len(qa)
            local_errors = {
                'sample_symmetry': np.abs(sampled - sampled.swapaxes(1, 2)).max(),
                'sample_row_sum_vs_pred_contribs': np.abs(
                    sampled.sum(axis=2, dtype=np.float64) - ordinary
                ).max(),
                'sample_column_sum_vs_pred_contribs': np.abs(
                    sampled.sum(axis=1, dtype=np.float64) - ordinary
                ).max(),
            }
            for name, value in local_errors.items():
                errors[name] = max(errors[name], float(value))
    if not np.isfinite(margin).all() or max(errors.values()) > ATOL:
        raise ValueError(f'SHAP checks failed: {errors}')
    return main, total, margin, {'sample_qa_rows': n_qa, 'max_abs_errors': errors}


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_checkpoint(path, signature, shape):
    with np.load(path, allow_pickle=False) as saved:
        main, total = saved['main'], saved['total']
        details = json.loads(str(saved['details']))
    if (details['signature'] != signature or main.shape != shape or total.shape != shape
            or not np.isfinite(main).all() or not np.isfinite(total).all()):
        raise ValueError(f'Checkpoint does not match this run: {path}')
    return main, total, details


def run(original, out, threads, workers, batch_rows, until, source_override=None):
    training_path = original / '建模元数据.json'
    training = json.loads(training_path.read_text(encoding='utf-8'))
    source = source_override or Path(training['source'])
    source_hash = sha256(source)
    if source_hash != training['source_sha256'] or training['test_start'] != TEST_START.date().isoformat():
        raise ValueError('Source or holdout boundary differs from the saved model metadata')
    saved = training['models']['weather_o3']
    records = load_records(source)
    design, specs, _ = design_matrix(records)
    columns, rounds = saved['features'], saved['selection']['rounds']
    if columns != specs['weather_o3'] or len(columns) != 27 or rounds != 516:
        raise ValueError('Unexpected saved model specification')
    train_mask = records.Date.lt(TEST_START)
    train = records.loc[train_mask].reset_index(drop=True)
    test = records.loc[~train_mask].reset_index(drop=True)
    if len(train) != 28342 or (len(test), test.Date.nunique(), test.Date.max().date().isoformat()) != (
        training['test_records'], training['test_days'], training['test_end']
    ):
        raise ValueError('Unexpected final training or holdout coverage')
    prediction_path = original / '测试集逐站逐日预测.csv'
    shap_path = original / '测试集_SHAP_weather_o3.csv'
    reference_pred = pd.read_csv(prediction_path, parse_dates=['Date'])
    reference_shap = pd.read_csv(shap_path, parse_dates=['Date'])
    assert_aligned(test, reference_pred)
    assert_aligned(test, reference_shap)
    row_ids = test.source_excel_row.to_numpy(dtype=np.int64)
    if len(np.unique(row_ids)) != len(test):
        raise ValueError('Holdout source rows are not unique')

    model_path = original / '模型' / 'weather_o3.ubj'
    params = {**saved['parameters'], 'nthread': threads, 'device': 'cpu'}
    strata, catalog = stratified_blocks(train)
    training_matrix = design.loc[train_mask, columns].to_numpy(dtype=np.float32)
    training_target = train.CPM.to_numpy(dtype=np.float32)
    holdout = design.loc[~train_mask, columns].to_numpy(dtype=np.float32)
    shape = (len(holdout), len(FEATURES))
    config = {
        'version': 1, 'XGBoost': xgb.__version__, 'source_sha256': source_hash,
        'training_metadata_sha256': sha256(training_path), 'model_sha256': sha256(model_path),
        'reference_prediction_sha256': sha256(prediction_path),
        'reference_SHAP_sha256': sha256(shap_path), 'parameters': params, 'rounds': rounds,
        'ordered_model_features': columns, 'feature_names': FEATURES,
        'test_row_ids_sha256': hashlib.sha256(row_ids.tobytes()).hexdigest(),
        'block_days': BLOCK_DAYS, 'repeats': REPEATS, 'resampling_seed_base': SEED,
        'batch_rows': batch_rows, 'qa_step': QA_STEP, 'absolute_error_tolerance': ATOL,
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoints = out / '.checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    baseline_path = checkpoints / 'baseline.npz'
    if not baseline_path.exists():
        baseline = xgb.Booster()
        baseline.load_model(model_path)
        baseline.set_param({'nthread': threads, 'device': 'cpu'})
        if baseline.feature_names != columns or baseline.num_boosted_rounds() != rounds:
            raise ValueError('Saved Booster feature order or round count mismatch')
        main, total, margin, qa = extract_shap(baseline, holdout, columns, batch_rows, threads)
        qa['saved_prediction_max_error'] = float(np.max(np.abs(margin - reference_pred.pred_weather_o3)))
        qa['saved_ordinary_SHAP_max_error'] = float(np.max(np.abs(
            total - reference_shap[SHAP_LABELS].to_numpy()
        )))
        if max(qa['saved_prediction_max_error'], qa['saved_ordinary_SHAP_max_error']) > ATOL:
            raise ValueError(f'Saved model differs from previous predictions or SHAP: {qa}')
        atomic_npz(baseline_path, main=main, total=total,
                   details=json.dumps({'signature': signature, **qa}))
    baseline_main, baseline_total, baseline_details = read_checkpoint(baseline_path, signature, shape)

    def refit(rep):
        seed = SEED + rep
        rows, draws = sample_rows(strata, seed)
        start = perf_counter()
        matrix = xgb.DMatrix(
            training_matrix[rows], label=training_target[rows], feature_names=columns, nthread=threads
        )
        model = xgb.train(params, matrix, num_boost_round=rounds)
        fit_seconds = perf_counter() - start
        main, total, _, qa = extract_shap(model, holdout, columns, batch_rows, threads)
        return main, total, {
            'signature': signature, 'replicate': rep, 'resampling_seed': seed,
            'training_rows': len(rows), 'unique_training_rows': int(np.unique(rows).size),
            'draws_by_stratum': draws, 'fit_seconds': fit_seconds,
            'explanation_seconds': perf_counter() - start - fit_seconds, **qa,
        }

    missing = [rep for rep in range(1, until + 1) if not (checkpoints / f'{rep:03d}.npz').exists()]
    print('BOOTSTRAP_START', 'pending', len(missing), 'workers', workers, 'threads', threads, flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(refit, rep): rep for rep in missing}
        for future in as_completed(futures):
            rep = futures[future]
            main, total, details = future.result()
            atomic_npz(checkpoints / f'{rep:03d}.npz', main=main, total=total, details=json.dumps(details))
            print('REPLICATE_VERIFIED', rep, details['training_rows'],
                  round(details['fit_seconds'], 2), round(details['explanation_seconds'], 2), flush=True)

    if until < REPEATS:
        print('BOOTSTRAP_CHECKPOINTS_READY', until, flush=True)
        return
    bootstrap_main = np.empty((REPEATS, *shape), dtype=np.float32)
    bootstrap_total = np.empty_like(bootstrap_main)
    replicate_metadata = []
    for rep in range(1, REPEATS + 1):
        main, total, details = read_checkpoint(checkpoints / f'{rep:03d}.npz', signature, shape)
        if details['replicate'] != rep:
            raise ValueError('Checkpoint replicate mismatch')
        bootstrap_main[rep - 1], bootstrap_total[rep - 1] = main, total
        replicate_metadata.append(details)
    result_path = out / 'bootstrap_shap.npz'
    atomic_npz(
        result_path, feature_names=np.asarray(FEATURES), test_row_ids=row_ids,
        baseline_main=baseline_main, baseline_total=baseline_total,
        bootstrap_main=bootstrap_main, bootstrap_total=bootstrap_total,
    )
    metadata = {
        **config, 'signature': signature, 'output_sha256': sha256(result_path),
        'source': str(source.resolve()), 'baseline_model': str(model_path.resolve()),
        'training_rows': len(train), 'test_rows': len(test), 'test_sites': test.Site.nunique(),
        'test_days': test.Date.nunique(), 'test_start': TEST_START.date().isoformat(),
        'test_end': training['test_end'], 'test_row_ids': 'source_excel_row in saved test order',
        'resampling': 'Observed calendar blocks anchored at the season start. Draw the same number '
                      'of blocks with replacement within each research year and season. Keep all '
                      'site rows within each selected block and preserve multiple draws.',
        'draw_indexing': 'Each integer is a zero-based position in the corresponding stratum blocks list.',
        'explained_set': 'The same original holdout records for the saved model and all refits.',
        'main': 'Diagonal element from exact XGBoost pred_interactions.',
        'total': 'Row sum of the full interaction matrix for that feature, including its diagonal.',
        'qa_sampling': 'Every 64th holdout row starting with row 0 for symmetry and ordinary SHAP sums.',
        'strata': catalog, 'baseline': baseline_details, 'replicate_diagnostics': replicate_metadata,
    }
    atomic_json(out / 'bootstrap_shap_metadata.json', metadata)
    print('BOOTSTRAP_COMPLETE', result_path, bootstrap_main.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-rows', type=int, default=512)
    parser.add_argument('--until', type=int, default=REPEATS)
    args = parser.parse_args()
    if min(args.threads, args.workers, args.batch_rows, args.until) < 1 or args.until > REPEATS:
        parser.error('Positive thread, worker and batch counts required, with --until in 1..100')
    run(args.original, args.out, args.threads, args.workers, args.batch_rows, args.until, args.source)
