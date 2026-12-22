"""Explain the full-data Changsha fit and refit it under date-block resampling."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from time import perf_counter

from bootstrap_changsha_threshold_refits import (
    ATOL, BLOCK_DAYS, FEATURES, QA_STEP, REPEATS, SHAP_LABELS, atomic_json,
    atomic_npz, extract_shap, read_checkpoint, sample_rows, stratified_blocks,
)
from compute_changsha_shap_interactions import RECORD_FIELDS, sha256
from model_changsha_pm25_ozone import (
    OUT as ORIGINAL, ROOT, SEED, design_matrix, grouped_shap, load_records, write_csv,
)

import numpy as np
import pandas as pd
import xgboost as xgb


OUT = ROOT / 'outputs' / 'changsha_shap_full_bootstrap_20261107'
MODEL = 'weather_o3'
SHAP_KEYS = ['source_excel_row', 'Site', 'Date', 'get_season', 'CO3', 'Day_RH']


def explain_baseline(model, data, values, columns, groups, output_paths, threads, batch_rows):
    matrix = xgb.DMatrix(values, feature_names=columns, nthread=threads)
    predicted = model.predict(matrix, output_margin=True)
    ordinary, ordinary_error = grouped_shap(model, matrix, predicted, columns, groups)
    write_csv(pd.concat([data[SHAP_KEYS], ordinary], axis=1), output_paths['ordinary_shap'])
    print('FULL_ORDINARY_SHAP_READY', output_paths['ordinary_shap'], flush=True)
    expected = ordinary[SHAP_LABELS].to_numpy()
    target = [columns.index(name) for name in FEATURES]
    rh, o3 = target[:2]
    main, total = np.empty_like(expected, dtype=np.float32), np.empty_like(expected, dtype=np.float32)
    single_phi, double_phi = np.empty(len(data), dtype=np.float32), np.empty(len(data), dtype=np.float32)
    errors = {'all_rows_matrix_sum_vs_margin': 0., 'selected_rows_sum_vs_grouped_SHAP': 0.,
              'selected_columns_sum_vs_grouped_SHAP': 0., 'sample_symmetry': 0.}
    for start in range(0, len(data), batch_rows):
        stop = min(start + batch_rows, len(data))
        batch = xgb.DMatrix(values[start:stop], feature_names=columns, nthread=threads)
        raw = model.predict(
            batch, pred_interactions=True, approx_contribs=False, strict_shape=True
        )
        if raw.shape != (stop - start, 1, len(columns) + 1, len(columns) + 1):
            raise ValueError(f'Unexpected full-fit interaction output shape: {raw.shape}')
        interactions = raw[:, 0]
        if not np.isfinite(interactions).all():
            raise ValueError('Nonfinite interaction values in the full-data fit')
        main[start:stop] = interactions[:, target, target]
        total[start:stop] = interactions[:, target, :].sum(axis=2, dtype=np.float64)
        single_phi[start:stop] = interactions[:, rh, o3]
        double_phi[start:stop] = interactions[:, rh, o3] + interactions[:, o3, rh]
        sampled = interactions[(-start) % QA_STEP::QA_STEP]
        local_errors = {
            'all_rows_matrix_sum_vs_margin': np.abs(
                interactions.sum(axis=(1, 2), dtype=np.float64) - predicted[start:stop]
            ).max(),
            'selected_rows_sum_vs_grouped_SHAP': np.abs(
                total[start:stop] - expected[start:stop]
            ).max(),
            'selected_columns_sum_vs_grouped_SHAP': np.abs(
                interactions[:, :, target].sum(axis=1, dtype=np.float64) - expected[start:stop]
            ).max(),
            'sample_symmetry': np.abs(sampled - sampled.swapaxes(1, 2)).max(initial=0.),
        }
        for key, value in local_errors.items():
            errors[key] = max(errors[key], float(value))
    if not np.isfinite(predicted).all() or max(errors.values()) > ATOL:
        raise ValueError(f'Full-data fit SHAP check exceeded tolerance: {errors}')
    np.testing.assert_array_equal(double_phi, 2 * single_phi)
    pair = data[RECORD_FIELDS].copy()
    pair['weather_o3_Phi_RH_O3'] = single_phi
    pair['weather_o3_2Phi_RH_O3'] = double_phi
    pair['weather_o3_main_RH'] = main[:, 0]
    pair['weather_o3_main_O3'] = main[:, 1]
    pair['weather_o3_SHAP_RH'] = total[:, 0]
    pair['weather_o3_SHAP_O3'] = total[:, 1]
    pair['weather_o3_bias'] = ordinary['基准预测']
    pair['weather_o3_margin'] = predicted
    write_csv(pair, output_paths['interaction_csv'])
    return main, total, {'ordinary_SHAP_max_additivity_error': ordinary_error,
                        'max_abs_errors': errors}


def run(original, out, threads, workers, batch_rows, until, source_override=None):
    previous_path = original / '建模元数据.json'
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    source = source_override or Path(previous['source'])
    source_hash = sha256(source)
    if source_hash != previous['source_sha256']:
        raise ValueError('Source SHA256 differs from the validated training input')
    data = load_records(source)
    design, specs, groups = design_matrix(data)
    saved = previous['models'][MODEL]
    columns, rounds = saved['features'], saved['selection']['rounds']
    if columns != specs[MODEL] or len(columns) != 27 or rounds != 516:
        raise ValueError('Unexpected saved weather-plus-ozone model specification')
    row_ids = data.source_excel_row.to_numpy(dtype=np.int64)
    if len(np.unique(row_ids)) != len(data):
        raise ValueError('Full-data source row identifiers must be unique')
    values = design[columns].to_numpy(dtype=np.float32)
    target = data.CPM.to_numpy(dtype=np.float32)
    strata, catalog = stratified_blocks(data)
    if len(strata) != 40 or sum(map(len, strata)) != 280:
        raise ValueError('Expected 40 research-year seasonal strata and 280 calendar blocks')
    params = {**saved['parameters'], 'nthread': threads, 'device': 'cpu'}
    shape = (len(data), len(FEATURES))
    config = {
        'version': 1, 'XGBoost': xgb.__version__, 'source_sha256': source_hash,
        'original_model_metadata_sha256': sha256(previous_path),
        'parameters': params, 'rounds': rounds, 'ordered_model_features': columns,
        'feature_names': FEATURES, 'row_ids_sha256': hashlib.sha256(row_ids.tobytes()).hexdigest(),
        'block_days': BLOCK_DAYS, 'repeats': REPEATS, 'resampling_seed_base': SEED,
        'batch_rows': batch_rows, 'qa_step': QA_STEP, 'absolute_error_tolerance': ATOL,
    }
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoints = out / '.checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    output_paths = {
        'full_model': out / '模型' / 'weather_o3_full.ubj',
        'ordinary_shap': out / '全样本_SHAP_weather_o3.csv',
        'interaction_csv': out / '全样本_湿度臭氧SHAP交互.csv',
    }
    output_paths['full_model'].parent.mkdir(exist_ok=True)

    def fit(indices=None):
        features, labels = (values, target) if indices is None else (values[indices], target[indices])
        matrix = xgb.DMatrix(features, label=labels, feature_names=columns, nthread=threads)
        return xgb.train(params, matrix, num_boost_round=rounds)

    baseline_path = checkpoints / 'baseline.npz'
    if not baseline_path.exists():
        started = perf_counter()
        full_model = fit()
        full_model.save_model(output_paths['full_model'])
        baseline_main, baseline_total, qa = explain_baseline(
            full_model, data, values, columns, groups, output_paths, threads, batch_rows
        )
        qa['seconds'] = perf_counter() - started
        qa['artifact_hashes'] = {name: sha256(path) for name, path in output_paths.items()}
        atomic_npz(baseline_path, main=baseline_main, total=baseline_total,
                   details=json.dumps({'signature': signature, **qa}))
        print('FULL_BASELINE_READY', qa, flush=True)
    baseline_main, baseline_total, baseline = read_checkpoint(baseline_path, signature, shape)
    if any(sha256(path) != baseline['artifact_hashes'][name] for name, path in output_paths.items()):
        raise ValueError('Full-fit output differs from its baseline checkpoint')

    def refit(rep):
        seed = SEED + rep
        indices, draws = sample_rows(strata, seed)
        started = perf_counter()
        model = fit(indices)
        fit_seconds = perf_counter() - started
        main, total, _, qa = extract_shap(model, values, columns, batch_rows, threads)
        return main, total, {
            'signature': signature, 'replicate': rep, 'resampling_seed': seed,
            'training_rows': len(indices), 'unique_training_rows': int(np.unique(indices).size),
            'draws_by_stratum': draws, 'fit_seconds': fit_seconds,
            'explanation_seconds': perf_counter() - started - fit_seconds, **qa,
        }

    pending = [rep for rep in range(1, until + 1) if not (checkpoints / f'{rep:03d}.npz').exists()]
    print('FULL_BOOTSTRAP_START', len(pending), 'workers', workers, 'threads', threads, flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(refit, rep): rep for rep in pending}
        for future in as_completed(futures):
            rep = futures[future]
            main, total, details = future.result()
            atomic_npz(checkpoints / f'{rep:03d}.npz', main=main, total=total, details=json.dumps(details))
            print('FULL_REPLICATE_VERIFIED', rep, details['training_rows'],
                  round(details['fit_seconds'], 2), round(details['explanation_seconds'], 2), flush=True)
    if until < REPEATS:
        return

    bootstrap_main = np.empty((REPEATS, *shape), dtype=np.float32)
    bootstrap_total = np.empty_like(bootstrap_main)
    replicates = []
    for rep in range(1, REPEATS + 1):
        main, total, details = read_checkpoint(checkpoints / f'{rep:03d}.npz', signature, shape)
        if details['replicate'] != rep:
            raise ValueError('Checkpoint replicate mismatch')
        bootstrap_main[rep - 1], bootstrap_total[rep - 1] = main, total
        replicates.append(details)
    result = out / 'bootstrap_shap.npz'
    atomic_npz(
        result, feature_names=np.asarray(FEATURES), row_ids=row_ids, test_row_ids=row_ids,
        baseline_main=baseline_main, baseline_total=baseline_total,
        bootstrap_main=bootstrap_main, bootstrap_total=bootstrap_total,
    )
    metadata = {
        **config, 'signature': signature, 'output_sha256': sha256(result),
        'source': str(source.resolve()), 'original_model_metadata': str(previous_path.resolve()),
        'artifacts': {name: str(path.relative_to(out)) for name, path in output_paths.items()},
        'training_rows': len(data), 'explained_rows': len(data), 'sites': data.Site.nunique(),
        'dates': data.Date.nunique(), 'date_start': data.Date.min().date().isoformat(),
        'date_end': data.Date.max().date().isoformat(),
        'row_ids': 'source_excel_row in Date then Site order. test_row_ids is a compatibility alias.',
        'resampling': 'Observed 14-day blocks anchored at season start, sampled with replacement '
                      'within research year and season at the original block count. All sites '
                      'within each date and all repeated block draws are retained.',
        'draw_indexing': 'Zero-based position within the corresponding stratum blocks list.',
        'explained_set': 'Full original data for the full fit and each bootstrap refit.',
        'main': 'Diagonal element from exact XGBoost pred_interactions.',
        'total': 'Row sum of the full exact interaction matrix.',
        'scope': 'In-sample interpretation for the full fit. Refit explanations share the full '
                 'fixed reference records, including rows in training samples.',
        'qa_sampling': f'Every {QA_STEP}th reference row from row 0 for refit symmetry and row/column sums.',
        'strata': catalog, 'baseline': baseline, 'replicate_diagnostics': replicates,
    }
    atomic_json(out / 'bootstrap_shap_metadata.json', metadata)
    print('FULL_BOOTSTRAP_COMPLETE', result, bootstrap_main.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-rows', type=int, default=4096)
    parser.add_argument('--until', type=int, default=REPEATS)
    args = parser.parse_args()
    if min(args.threads, args.workers, args.batch_rows, args.until) < 1 or args.until > REPEATS:
        parser.error('Positive execution counts required, with --until in 1..100')
    run(args.original, args.out, args.threads, args.workers, args.batch_rows, args.until, args.source)
