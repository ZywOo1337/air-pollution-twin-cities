"""Read-only, full-range observed-versus-OOF density diagnostics.

Requires the final independently audited core56 metadata before plotting. No
producer/model imports, model fits, prediction generation, clipping, sampling,
outer-year model selection, or new tail-threshold estimation are performed.
``--check-inputs`` validates the static contract without creating artifacts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))
for option in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(option, '1')

import numpy as np
import pandas as pd

BASE = ROOT / 'outputs/changsha_optimization_20261112'
EVAL = BASE / '独立评价'
MAIN = BASE / '模型训练'
OUT = BASE / '论文图_v3/OOF密度诊断_v3'
SOURCE = ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv'
KEYS = ['source_excel_row', 'Site', 'Date']
TARGETS = ['CPM', 'CO3']
LABELS = {'CPM': 'PM₂.₅', 'CO3': 'O₃'}
MODELS = ['v2_history_XGB', 'main_global', 'main_season_gate', 'main_hybrid']
MODEL_LABELS = {
    'v2_history_XGB': '前轮v2 · XGB35',
    'main_global': '主49 · 全年选路',
    'main_season_gate': '主49 · 季节选路',
    'main_hybrid': '主49 · 预设hybrid路线',
}
EXPECTED_COUNTS = {'main': 14, 'catboost': 14, 'background': 28}
EXPECTED_KEYS = 24974
CORE_META = EVAL / '独立评价计算元数据_v3.json'
INPUT_NAMES = ['已核同键全部预测_v3.csv', '独立OOF评分_v3.csv', '训练分位阈值_v3.csv']
MANIFEST = 'OOF密度诊断_v3_总元数据.json'
INPUT_HASHES = {}
OUTPUTS = []


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def track(path, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    if expected is not None and actual != expected:
        raise ValueError('Input SHA256 differs: ' + str(path))
    old = INPUT_HASHES.get(str(path))
    if old is not None and old != actual:
        raise ValueError('Input changed during this run: ' + str(path))
    INPUT_HASHES[str(path)] = actual
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8-sig'))


def read_csv(path, dates=()):
    return pd.read_csv(track(path), float_precision='round_trip', parse_dates=list(dates) or None)


def close(actual, expected, tolerance=0):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite values or mismatched numeric shapes.')
    if np.max(np.abs(actual - expected), initial=0) > tolerance:
        raise ValueError('Numeric identity/score check failed.')


def static_contract():
    protocol = read_json(MAIN / '运行协议.json')
    track(SOURCE, protocol['source_sha256'])
    source = read_csv(SOURCE, ['Date']).sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    if len(source) != 35646 or source.Site.nunique() != 10 or source[KEYS].isna().any().any() or source.duplicated(KEYS).any():
        raise ValueError('The original complete source contract changed.')
    reference = source[source.custom_year.between(2018, 2024)].reset_index(drop=True)
    if len(reference) != EXPECTED_KEYS or reference.source_excel_row.duplicated().any():
        raise ValueError('Expected the fixed 24,974 distinct source-row OOF keys.')
    return reference


def owner_hash(metadata, path):
    relative = str(Path(path).relative_to(EVAL))
    keys = [relative, relative.replace('\\', '/'), relative.replace('/', '\\')]
    expected = next((metadata['output_sha256'][key] for key in keys if key in metadata['output_sha256']), None)
    if expected is None:
        raise ValueError('No core completion hash owns input: ' + str(path))
    track(path, expected)


def metrics(observed, predicted):
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    if not len(observed) or not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise ValueError('Scores require finite, nonempty paired values.')
    error = predicted - observed
    total = np.square(observed - observed.mean()).sum()
    if total <= 0:
        raise ValueError('R² requires nonconstant observations.')
    return {'n_records': len(observed), 'RMSE': float(np.sqrt(np.square(error).mean())),
            'MAE': float(np.abs(error).mean()), 'R2': float(1 - np.square(error).sum() / total),
            'bias': float(error.mean()), 'observed_min': float(observed.min()),
            'observed_max': float(observed.max()), 'predicted_min': float(predicted.min()),
            'predicted_max': float(predicted.max()), 'negative_prediction_count': int((predicted < 0).sum()),
            'nonpositive_prediction_count': int((predicted <= 0).sum())}


def load_completed(reference):
    if not CORE_META.exists():
        raise RuntimeError('Wait for the completed core56 independent metadata before plotting.')
    meta = read_json(CORE_META)
    if meta.get('status') != 'complete' or meta.get('completion_counts') != EXPECTED_COUNTS:
        raise ValueError('All 14 main +14 CatBoost +28 background audits must be complete.')
    if meta.get('OOF_keys_each_target') != EXPECTED_KEYS or meta.get('all56_hash_key_chronology_inner_native_model_component_audits_PASS') is not True:
        raise ValueError('The final full-key/component audit contract is not satisfied.')
    if meta.get('predictions_clipped') is not False:
        raise ValueError('Only native, unclipped audited predictions are accepted.')
    bindings_path = EVAL / '生产结果接口绑定.json'
    track(bindings_path, meta['producer_bindings_sha256'])
    bindings = read_json(bindings_path)
    for key, path in bindings['paths'].items():
        track(path, bindings['sha256'][key])
    track(EVAL / '评价科学协议.json', meta['scientific_protocol_sha256'])
    for name in INPUT_NAMES:
        owner_hash(meta, EVAL / name)
    wide = read_csv(EVAL / INPUT_NAMES[0], ['Date'])
    scores = read_csv(EVAL / INPUT_NAMES[1])
    cuts = read_csv(EVAL / INPUT_NAMES[2])
    expected_pairs = {(target, year) for target in TARGETS for year in range(2018, 2025)}
    if cuts.duplicated(['target', 'outer_year']).any() or set(zip(cuts.target, cuts.outer_year)) != expected_pairs:
        raise ValueError('Training-P90 threshold target/outer-year keys differ.')
    if len(wide) != 2 * EXPECTED_KEYS or set(wide.target) != set(TARGETS):
        raise ValueError('Expected exactly two complete target OOF tables.')
    parts, metric_rows = {}, []
    for target in TARGETS:
        frame = wide[wide.target.eq(target)].sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
        if len(frame) != EXPECTED_KEYS or frame.duplicated(KEYS).any() or frame.source_excel_row.duplicated().any():
            raise ValueError('Incomplete or duplicated same-key target predictions.')
        pd.testing.assert_frame_equal(frame[KEYS], reference[KEYS], check_dtype=False, check_exact=True)
        for field in ['custom_year', 'get_season', 'Regime_code']:
            if not frame[field].eq(reference[field]).all():
                raise ValueError('Source context differs: ' + field)
        if not frame.outer_year.eq(frame.custom_year).all():
            raise ValueError('Outer research-year identity differs.')
        close(frame[target], reference[target])
        if not set(MODELS).issubset(frame.columns) or not np.isfinite(frame[MODELS].to_numpy(float)).all():
            raise ValueError('The four fixed model columns must be finite and complete.')
        thresholds = cuts[cuts.target.eq(target)][['outer_year', 'training_P90']]
        frame = frame.merge(thresholds, on='outer_year', how='left', sort=False, validate='many_to_one')
        if not np.isfinite(frame.training_P90.to_numpy(float)).all():
            raise ValueError('Missing/nonfinite earlier-training P90 threshold.')
        frame['is_training_P90_tail'] = frame[target].ge(frame.training_P90)
        for model in MODELS:
            for subset, mask in [('all', np.ones(len(frame), bool)), ('training_P90', frame.is_training_P90_tail.to_numpy())]:
                observed, predicted = frame.loc[mask, target].to_numpy(), frame.loc[mask, model].to_numpy()
                actual = metrics(observed, predicted)
                row = scores[scores.target.eq(target) & scores.model.eq(model) & scores.scope.eq('pooled') & scores['group'].eq('ALL') & scores.subset.eq(subset)]
                if len(row) != 1 or int(row.n_records.iloc[0]) != len(observed):
                    raise ValueError('Missing/duplicated audited overall or training-P90 score.')
                close(row[['RMSE', 'MAE', 'R2', 'bias']].iloc[0], [actual[key] for key in ['RMSE', 'MAE', 'R2', 'bias']], 2e-6)
                metric_rows.append({'target': target, 'model': model, 'subset': subset, **actual})
        parts[target] = frame
    return meta, scores, parts, pd.DataFrame(metric_rows)


def output_csv(frame, name):
    path = OUT / name
    frame.to_csv(path, index=False, encoding='utf-8-sig', float_format='%.17g', date_format='%Y-%m-%d')
    OUTPUTS.append(path)
    return path


def check_inputs():
    INPUT_HASHES.clear()
    reference = static_contract()
    present = {name: (EVAL / name).exists() for name in [CORE_META.name, *INPUT_NAMES]}
    ready = False
    if all(present.values()):
        load_completed(reference)
        ready = True
    result = {'mode': 'read_only_static_check', 'static_contract': 'PASS',
              'OOF_keys_each_target': len(reference), 'fixed_models': MODELS,
              'final_files_present': present, 'ready_for_default_run': ready,
              'concentration_scale': 'untransformed original source values; source units remain unconfirmed',
              'tail_definition': 'observed >= each outer-year earlier-training P90; never OOF P90',
              'input_sha256': INPUT_HASHES, 'writes_performed': 0, 'model_fits_performed': 0}
    print(json.dumps(result, ensure_ascii=False, indent=2))


def draw(parts, verified_metrics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib import patheffects

    for font in [Path('C:/Windows/Fonts/times.ttf'), Path('C:/Windows/Fonts/msyh.ttc')]:
        if font.exists():
            font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': ['Times New Roman', 'Microsoft YaHei', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'svg.fonttype': 'none', 'font.size': 10,
                         'axes.linewidth': .8, 'savefig.dpi': 450})
    figure_details, hexcells = {}, []
    for target in TARGETS:
        frame = parts[target]
        observed = frame[target].to_numpy(float)
        values = frame[MODELS].to_numpy(float)
        actual_min = float(min(observed.min(), values.min()))
        actual_max = float(max(observed.max(), values.max()))
        lower = min(0., actual_min)
        span = max(actual_max - lower, 1.)
        extent = (lower - .025 * span, actual_max + .025 * span)
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 11.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=.09, right=.875, bottom=.145, top=.91, wspace=.24, hspace=.26)
        collections, counts_by_model = [], {}
        for index, (ax, model) in enumerate(zip(axes.flat, MODELS)):
            predicted = frame[model].to_numpy(float)
            density = ax.hexbin(observed, predicted, gridsize=70,
                                extent=(*extent, *extent), mincnt=1, cmap='viridis',
                                linewidths=0, norm=LogNorm(vmin=1, vmax=2), rasterized=False)
            counts = np.asarray(density.get_array(), float)
            centers = np.asarray(density.get_offsets(), float)
            if not np.isfinite(counts).all() or int(round(counts.sum())) != EXPECTED_KEYS or not np.equal(counts, np.round(counts)).all():
                raise ValueError('Hexbin counts must retain all 24,974 station-days for every model.')
            counts_by_model[model] = {'occupied_hexcells': len(counts), 'records_in_hexcells': int(counts.sum()),
                                      'maximum_hexcell_count': int(counts.max())}
            hexcells.append(pd.DataFrame({'target': target, 'model': model,
                                          'hexcell_index': np.arange(len(counts)),
                                          'observed_center': centers[:, 0], 'predicted_center': centers[:, 1],
                                          'station_day_count': np.round(counts).astype(int)}))
            collections.append(density)
            ax.plot(extent, extent, color='#bf2346', lw=1.25, ls='--', label='1:1',
                    path_effects=[patheffects.Stroke(linewidth=2.3, foreground='white'), patheffects.Normal()])
            ax.set_xlim(extent); ax.set_ylim(extent); ax.set_aspect('equal', adjustable='box')
            ax.set_title(f'({chr(97 + index)}) {MODEL_LABELS[model]}', loc='left', fontsize=12, pad=9)
            rows = verified_metrics[verified_metrics.target.eq(target) & verified_metrics.model.eq(model)].set_index('subset')
            all_row, tail_row = rows.loc['all'], rows.loc['training_P90']
            annotation = (f'RMSE {all_row.RMSE:.2f}    R² {all_row.R2:.3f}\n'
                          f'偏差 {all_row.bias:+.2f}    n={int(all_row.n_records):,}\n'
                          f'训练P90尾部 RMSE {tail_row.RMSE:.2f} (n={int(tail_row.n_records):,})')
            ax.text(.035, .965, annotation, transform=ax.transAxes, va='top', ha='left', fontsize=9.3,
                    linespacing=1.45, color='#17212b',
                    path_effects=[patheffects.Stroke(linewidth=2, foreground='white'), patheffects.Normal()])
            ax.legend(loc='lower right', frameon=False, fontsize=9.5, handlelength=2.5)
            ax.set_xlabel(f'观测 {LABELS[target]}（原表浓度单位）', fontsize=10)
            ax.set_ylabel(f'OOF预测 {LABELS[target]}（原表浓度单位）', fontsize=10)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.tick_params(labelbottom=True, labelleft=True, labelsize=9)
            ax.set_axisbelow(True); ax.grid(color='#d9dfe5', lw=.4, alpha=.65)
            ax.spines[['top', 'right']].set_visible(False)
        vmax = max(detail['maximum_hexcell_count'] for detail in counts_by_model.values())
        for density in collections:
            density.set_norm(LogNorm(vmin=1, vmax=max(vmax, 2)))
        colorbar = fig.colorbar(collections[0], cax=fig.add_axes([.91, .285, .023, .455]))
        ticks = sorted(set([1, *[10 ** power for power in range(1, 7) if 10 ** power < vmax], vmax]))
        colorbar.set_ticks(ticks)
        colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f'{int(round(value)):,}'))
        colorbar.ax.minorticks_off()
        colorbar.set_label('每六边形站点日数（对数色标）', fontsize=10, labelpad=10)
        fig.text(.09, .965, f'{LABELS[target]}：观测与时间外OOF预测密度', fontsize=16, weight='bold')
        fig.text(.09, .935, '固定24,974条共同站点日；四种预设管线，全量原始预测。', fontsize=10.5)
        fig.text(.09, .092, '四面板共用原尺度坐标范围与log计数色标；包含所有高值及负预测；红虚线为1:1。', fontsize=9)
        fig.text(.09, .066, 'hybrid为预设管线，按内层验证确定；不按外年结果挑选或拼接最优模型。尾部用各外年训练P90。', fontsize=9)
        fig.text(.09, .040, '原表浓度单位尚待来源确认，未作单位换算；既有年度回测上的开发比较，不称全新盲测。', fontsize=9)
        stem = f'Fig08{chr(97 + TARGETS.index(target))}_{target}_观测与OOF预测_hexbin密度'
        for suffix in ['.png', '.svg']:
            path = OUT / (stem + suffix)
            fig.savefig(path, dpi=450, facecolor='white', metadata={'Creator': 'Read-only OOF density diagnostic'})
            OUTPUTS.append(path)
        plt.close(fig)
        figure_details[target] = {'models': MODELS, 'OOF_keys': EXPECTED_KEYS,
                                  'actual_full_range_min': actual_min, 'actual_full_range_max': actual_max,
                                  'shared_observed_and_predicted_axis_limits': list(extent),
                                  'axis_scale': 'linear, untransformed original source concentration values',
                                  'concentration_unit_confirmed': False,
                                  'shared_color_scale': {'type': 'log_count', 'min': 1, 'max': max(vmax, 2), 'colormap': 'viridis'},
                                  'gridsize': 70, 'hexcells': counts_by_model}
    output_csv(pd.concat(hexcells, ignore_index=True), 'OOF密度诊断_全部占用hexcell中心与计数.csv')
    return figure_details, matplotlib.__version__


def run():
    INPUT_HASHES.clear(); OUTPUTS.clear()
    reference = static_contract()
    meta, scores, parts, verified_metrics = load_completed(reference)
    # No output directory or plot is created until all final gates and metrics pass.
    OUT.mkdir(parents=True, exist_ok=True)
    paired = []
    for target, frame in parts.items():
        part = frame[[*KEYS, 'outer_year', 'custom_year', 'get_season', 'Regime_code', *MODELS,
                      'training_P90', 'is_training_P90_tail']].copy()
        part.insert(0, 'target', target)
        part['observed'] = frame[target].to_numpy()
        paired.append(part)
    output_csv(pd.concat(paired, ignore_index=True), 'OOF密度诊断_完整同键观测与四模型预测.csv')
    output_csv(verified_metrics, 'OOF密度诊断_总体及训练P90实际评分.csv')
    # Preserve annual, seasonal, regime, site, and tail counterexamples present in core.
    output_csv(scores[scores.model.isin(MODELS)].copy(), 'OOF密度诊断_四模型所有原有评分情境.csv')
    contrasts = []
    for (target, subset), group in verified_metrics.groupby(['target', 'subset'], sort=False):
        baseline = group[group.model.eq('v2_history_XGB')].iloc[0]
        for row in group.itertuples(index=False):
            contrasts.append({'target': target, 'subset': subset, 'model': row.model,
                              'baseline_model': 'v2_history_XGB', 'n_records': row.n_records,
                              'delta_RMSE_model_minus_v2': row.RMSE - baseline.RMSE,
                              'delta_R2_model_minus_v2': row.R2 - baseline.R2,
                              'delta_bias_model_minus_v2': row.bias - baseline.bias})
    output_csv(pd.DataFrame(contrasts), 'OOF密度诊断_总体及尾部相对前轮差值_含反例.csv')
    details, matplotlib_version = draw(parts, verified_metrics)
    for path, expected in INPUT_HASHES.items():
        if sha(path) != expected:
            raise ValueError('Audited input changed while plotting: ' + path)
    manifest = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'script': str(Path(__file__).resolve()), 'script_sha256': sha(__file__),
                'core_metadata_sha256': sha(CORE_META), 'completion_counts': meta['completion_counts'],
                'OOF_keys_each_target': EXPECTED_KEYS, 'fixed_models': MODELS,
                'model_selection_by_outer_results': False, 'new_model_fits': 0,
                'sampling': False, 'prediction_clipping': False, 'axis_truncation': False,
                'concentration_unit_confirmed': False, 'concentration_scale': 'original source values, no conversion',
                'bias_definition': 'prediction minus observed',
                'tail_definition': 'observed >= saved strictly earlier-training P90 for its target/outer year',
                'score_recomputed_and_core_matched_atol': 2e-6,
                'counterexamples_preserved': 'All four fixed models retained; full same-key data, all existing score contexts, and signed overall/tail differences exported.',
                'new_blind_test': False, 'dpi': 450, 'figure_count': 2,
                'runtime': {'python': platform.python_version(), 'numpy': np.__version__,
                            'pandas': pd.__version__, 'matplotlib': matplotlib_version},
                'figure_details': details, 'input_sha256': INPUT_HASHES,
                'frozen_inputs_unchanged': True, 'output_sha256': {path.name: sha(path) for path in OUTPUTS}}
    (OUT / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('V3_OOF_DENSITY_COMPLETE', str(OUT), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Read-only static contract/availability check; writes no plot or data artifacts.')
    arguments = parser.parse_args()
    if arguments.check_inputs:
        check_inputs()
    else:
        run()
