"""Calculate exact XGBoost RH × O3 SHAP interactions on the Changsha holdout."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from model_changsha_pm25_ozone import (
    OUT as MODEL_DIR, ROOT, TEST_START, design_matrix, load_records, np, pd,
    write_csv, xgb,
)


OUT = ROOT / 'outputs' / 'changsha_shap_summary_interactions_20261106'
MODELS = ('weather_o3', 'gases_o3')
KEYS = ['source_excel_row', 'Site', 'Date']
RECORD_FIELDS = [
    *KEYS, 'get_season', 'custom_year', 'Kmeans_cluster', 'Regime_code',
    'CPM', 'CO3', 'Day_RH',
]
ATOL = 0.001


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_aligned(actual, reference):
    pd.testing.assert_frame_equal(
        actual[KEYS].reset_index(drop=True), reference[KEYS], check_exact=True
    )


def model_interactions(model, design, prediction_ref, shap_ref, threads, batch_rows):
    rh = design.columns.get_loc('Day_RH')
    o3 = design.columns.get_loc('CO3')
    size = len(design.columns) + 1
    records = []
    start_time = perf_counter()
    for start in range(0, len(design), batch_rows):
        stop = min(start + batch_rows, len(design))
        matrix = xgb.DMatrix(design.iloc[start:stop], nthread=threads)
        interactions = model.predict(
            matrix, pred_interactions=True, approx_contribs=False, strict_shape=True
        )
        if interactions.shape != (stop - start, 1, size, size):
            raise ValueError(f'Unexpected interaction shape {interactions.shape}')
        values = interactions[:, 0]
        contributions = model.predict(
            matrix, pred_contribs=True, approx_contribs=False, strict_shape=True
        )[:, 0]
        margin = model.predict(matrix, output_margin=True, strict_shape=True)[:, 0]
        phi = values[:, rh, o3]
        reference = shap_ref.iloc[start:stop]
        batch = pd.DataFrame({
            'Phi_RH_O3': phi,
            '2Phi_RH_O3': phi + values[:, o3, rh],
            'SHAP_RH': contributions[:, rh],
            'SHAP_O3': contributions[:, o3],
            'main_RH': values[:, rh, rh],
            'main_O3': values[:, o3, o3],
            'bias': contributions[:, -1],
            'margin': margin,
            'symmetry_error': np.abs(values - values.swapaxes(1, 2)).max(axis=(1, 2)),
            'row_sum_error': np.abs(values.sum(axis=2, dtype=np.float64) - contributions).max(axis=1),
            'column_sum_error': np.abs(values.sum(axis=1, dtype=np.float64) - contributions).max(axis=1),
            'total_sum_error': np.abs(values.sum(axis=(1, 2), dtype=np.float64) - margin),
            'saved_prediction_error': np.abs(margin - prediction_ref.iloc[start:stop]),
            'saved_SHAP_RH_error': np.abs(contributions[:, rh] - reference['相对湿度']),
            'saved_SHAP_O3_error': np.abs(contributions[:, o3] - reference['O₃']),
        })
        records.append(batch)

    result = pd.concat(records, ignore_index=True)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError('Nonfinite interaction output')
    errors = result.filter(regex='_error$').max()
    if (errors > ATOL).any():
        raise ValueError(f'Additivity or alignment check exceeded {ATOL}: {errors.to_dict()}')
    return result, {
        'trees': model.num_boosted_rounds(),
        'feature_count': len(design.columns),
        'seconds': perf_counter() - start_time,
        'max_abs_errors': errors.to_dict(),
    }


def run(model_dir, out, threads, batch_rows, source_override=None):
    metadata_path = model_dir / '建模元数据.json'
    training = json.loads(metadata_path.read_text(encoding='utf-8'))
    source = source_override or Path(training['source'])
    source_hash = sha256(source)
    if source_hash != training['source_sha256']:
        raise ValueError('Source hash differs from the saved training metadata')
    if training['test_start'] != TEST_START.date().isoformat():
        raise ValueError('Holdout date differs from the saved training metadata')
    records = load_records(source)
    features, specs, _ = design_matrix(records)
    test = records.loc[records.Date.ge(TEST_START)]
    if (len(test), test.Date.nunique(), test.Date.max().date().isoformat()) != (
        training['test_records'], training['test_days'], training['test_end']
    ):
        raise ValueError('Holdout counts or dates differ from the saved training metadata')
    result = test[RECORD_FIELDS].reset_index(drop=True).copy()
    prediction_file = model_dir / '测试集逐站逐日预测.csv'
    prediction_ref = pd.read_csv(prediction_file, parse_dates=['Date'])
    assert_aligned(result, prediction_ref)

    model_metadata = {}
    for name in MODELS:
        columns = training['models'][name]['features']
        model_file = model_dir / '模型' / f'{name}.ubj'
        model = xgb.Booster()
        model.load_model(model_file)
        model.set_param({'nthread': threads, 'device': 'cpu'})
        if columns != specs[name] or columns != model.feature_names:
            raise ValueError(f'{name} feature order differs from the saved training metadata')
        if model.num_boosted_rounds() != training['models'][name]['selection']['rounds']:
            raise ValueError(f'{name} tree count differs from the saved training metadata')
        shap_file = model_dir / f'测试集_SHAP_{name}.csv'
        shap_ref = pd.read_csv(shap_file, parse_dates=['Date'])
        assert_aligned(result, shap_ref)
        output, diagnostics = model_interactions(
            model, features.loc[test.index, columns], prediction_ref[f'pred_{name}'],
            shap_ref, threads, batch_rows
        )
        result = pd.concat([result, output.add_prefix(f'{name}_')], axis=1)
        model_metadata[name] = {
            'file': str(model_file.resolve()),
            'sha256': sha256(model_file),
            'ordered_features': columns,
            'saved_shap_sha256': sha256(shap_file),
            **diagnostics,
        }
        print('INTERACTIONS_VERIFIED', name, diagnostics, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / '测试集_湿度臭氧SHAP交互.csv'
    write_csv(result, csv_path)
    metadata = {
        'source': str(source.resolve()),
        'source_sha256': source_hash,
        'training_metadata': str(metadata_path.resolve()),
        'training_metadata_sha256': sha256(metadata_path),
        'saved_prediction_sha256': sha256(prediction_file),
        'output_csv': csv_path.name,
        'output_csv_sha256': sha256(csv_path),
        'test_records': len(result),
        'test_days': test.Date.nunique(),
        'test_start': TEST_START.date().isoformat(),
        'test_end': training['test_end'],
        'test_sites': test.Site.nunique(),
        'key_columns': KEYS,
        'XGBoost': xgb.__version__,
        'prediction_options': {'pred_interactions': True, 'approx_contribs': False, 'strict_shape': True},
        'device': 'cpu',
        'nthread': threads,
        'batch_rows': batch_rows,
        'absolute_error_tolerance': ATOL,
        'interaction_terms': {
            'Phi_RH_O3': 'One off-diagonal element (Day_RH, CO3).',
            '2Phi_RH_O3': 'Sum of both symmetric off-diagonal elements (Day_RH, CO3) and (CO3, Day_RH).',
        },
        'output_scale': 'Original PM2.5 model margin scale. Source measurement unit and aggregation pending.',
        'models': model_metadata,
        'API_reference': 'https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.Booster.predict',
    }
    (out / 'SHAP交互计算元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('INTERACTIONS_COMPLETE', csv_path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--batch-rows', type=int, default=512)
    args = parser.parse_args()
    if min(args.threads, args.batch_rows) < 1:
        parser.error('--threads and --batch-rows must be positive')
    run(args.model_dir, args.out, args.threads, args.batch_rows, args.source)
