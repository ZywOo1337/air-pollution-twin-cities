"""Plot signed additive contributions from the completed Changsha seasonal routes.

Read-only consumer of sealed station-day predictions and contributions. The
standalone figure and its numerical evidence are written to a dedicated folder.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import check_changsha_attribution_stability_v3 as inputs

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


OUT = inputs.FIGURES / '双目标有符号贡献摘要'
CORE = inputs.BASE / '独立评价'
STEM = 'Fig09_双目标气象变量有符号贡献摘要'
MANIFEST = '双目标有符号贡献摘要_元数据.json'
ROUTE = 'season_gate'
COLORS = {'CPM': '#0C628B', 'CO3': '#A64D13'}
ABBREVIATIONS = {'前期降水': '前3日降水', '前期七日降水': '前7日降水',
                 '前期七日太阳辐射': '前7日太阳辐射'}
COMPONENTS = {p: [f'{p}::{g}' for g in inputs.GROUPS] for p in ('group', 'linear', 'tree')}
FIELDS = [*inputs.KEYS, *inputs.CONTEXT, 'outer_year', 'target', 'spec', 'target_value',
          'strategy', 'pipeline_id', 'prediction', 'linear_bias', 'tree_bias',
          *COMPONENTS['group'], *COMPONENTS['linear'], *COMPONENTS['tree']]


def read_part(path: Path, expected_hash: str) -> pd.DataFrame:
    return pd.read_csv(inputs.track(path, expected_hash), usecols=FIELDS,
                       parse_dates=['Date'], float_precision='round_trip')[FIELDS]


def checked_inputs():
    protocol = inputs.read_json(inputs.PROTOCOL)
    metadata = inputs.read_json(inputs.MAIN_META)
    signature = protocol['signature']
    if metadata['signature'] != signature or metadata['completed_folds'] != 14:
        raise ValueError('Expected the completed 14-fold main experiment.')
    inputs.track(inputs.ROOT / 'analysis/train_changsha_weather_optimization_v3.py',
                 protocol['script_sha256_at_start'])
    reference = inputs.load_reference(protocol, metadata)
    diagnostics, tables = {}, {}

    for target in inputs.TARGETS:
        setting = protocol['configurations'][target + '__' + inputs.SPEC]
        if set(setting['groups']) != set(inputs.GROUPS) or len(setting['features']) != 49:
            raise ValueError('The expected 26 contribution groups and 49 features must be present.')
        name = f'OOF_可加解释_{target}__{ROUTE}.csv'
        table = read_part(inputs.MAIN / name, metadata['output_sha256'][name])
        inputs.assert_keys(table, reference)

        for year in inputs.YEARS:
            fold = inputs.fold_folder(year, target)
            checkpoint = inputs.read_json(fold / '完成校验.json', metadata['fold_checkpoint_sha256'][f'{year}/{target}'])
            subset = table.loc[table.custom_year.eq(year)].reset_index(drop=True)
            if (checkpoint['signature'], checkpoint['target'], checkpoint['outer_year'], checkpoint['n_test']) != (
                    signature, target, year, len(subset)):
                raise ValueError(f'Fold identity differs: {target}/{year}')
            artifacts = checkpoint['artifact_sha256']
            per_fold = read_part(fold / f'OOF_可加解释_{ROUTE}.csv', artifacts[f'OOF_可加解释_{ROUTE}.csv'])
            pd.testing.assert_frame_equal(per_fold, subset, check_exact=True, check_dtype=False)
            pred = inputs.read_csv(fold / 'OOF预测.csv', artifacts['OOF预测.csv'])
            inputs.assert_keys(pred, subset)
            np.testing.assert_array_equal(subset.pipeline_id, pred[f'route_{ROUTE}'])
            np.testing.assert_allclose(subset.prediction, pred[f'pred_{ROUTE}'], rtol=0, atol=1e-6)

        if not (table.target.eq(target) & table.strategy.eq(ROUTE) & table.spec.eq(inputs.SPEC)
                & table.outer_year.eq(table.custom_year)).all():
            raise ValueError(f'Saved route, target or outer year differs: {target}')
        np.testing.assert_array_equal(table.target_value, reference[target])
        arrays = {prefix: table[names].to_numpy(float) for prefix, names in COMPONENTS.items()}
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError(f'Nonfinite contribution in {target}')
        group_delta = arrays['group'] - (arrays['linear'] + arrays['tree'])
        reconstructed = arrays['group'].sum(axis=1) + table.linear_bias + table.tree_bias
        prediction_delta = reconstructed - table.prediction
        np.testing.assert_allclose(group_delta, 0, rtol=0, atol=.003)
        np.testing.assert_allclose(prediction_delta, 0, rtol=0, atol=.003)
        diagnostics[target] = {'station_days': len(table), 'dates': table.Date.nunique(),
                               'group_reconstruction_max_abs': float(np.abs(group_delta).max()),
                               'prediction_reconstruction_max_abs': float(np.abs(prediction_delta).max())}
        tables[target] = table[[*inputs.KEYS, 'prediction', *COMPONENTS['group']]].copy()
    return tables, diagnostics


def check_core(tables: dict) -> dict:
    meta_path = CORE / '独立评价计算元数据_v3.json'
    metadata = inputs.read_json(meta_path)
    if (metadata['status'] != 'complete' or metadata['completion_counts'] != {'main': 14, 'catboost': 14, 'background': 28}
            or metadata['OOF_keys_each_target'] != 24974
            or metadata['all56_hash_key_chronology_inner_native_model_component_audits_PASS'] is not True):
        raise ValueError('Independent final audit is incomplete.')
    name = '已核同键全部预测_v3.csv'
    wide = inputs.read_csv(CORE / name, metadata['output_sha256'][name])
    for target, table in tables.items():
        subset = wide.loc[wide.target.eq(target)].reset_index(drop=True)
        pd.testing.assert_frame_equal(subset[inputs.KEYS], table[inputs.KEYS], check_exact=True, check_dtype=False)
        np.testing.assert_allclose(subset['main_' + ROUTE], table.prediction, rtol=0, atol=2e-6)
    return {'status': 'PASS', 'core_metadata_sha256': inputs.sha(meta_path), 'station_days_each_target': 24974}


def summarize(tables: dict) -> pd.DataFrame:
    rows = []
    for target, table in tables.items():
        values = table[COMPONENTS['group']].rename(columns={f'group::{g}': g for g in inputs.GROUPS})
        magnitude = values.abs().mean()
        denominator = magnitude.sum()
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError(f'Invalid contribution denominator: {target}')
        ranks = {group: rank for rank, group in enumerate(magnitude.loc[inputs.WEATHER].sort_values(
            ascending=False, kind='stable').index, 1)}
        for group in inputs.GROUPS:
            v = values[group].to_numpy()
            q05, q25, q50, q75, q95 = np.quantile(v, [.05, .25, .5, .75, .95])
            positive_n, negative_n = int((v > 0).sum()), int((v < 0).sum())
            rows.append({'target': target, 'route': ROUTE, 'feature_group': group,
                         'label': ABBREVIATIONS.get(group, group),
                         'group_type': 'weather' if group in ranks else 'calendar_or_site',
                         'weather_rank': ranks.get(group), 'n_station_days': len(v),
                         'mean_abs_contribution': magnitude[group], 'mean_signed_contribution': v.mean(),
                         'share_of_all_26_groups_pct': 100 * magnitude[group] / denominator,
                         'positive_n': positive_n, 'negative_n': negative_n,
                         'zero_n': len(v) - positive_n - negative_n,
                         'positive_pct': 100 * positive_n / len(v), 'negative_pct': 100 * negative_n / len(v),
                         'min': v.min(), 'p05': q05, 'p25': q25, 'p50': q50,
                         'p75': q75, 'p95': q95, 'max': v.max()})
    return pd.DataFrame(rows)


def draw(plot_data: pd.DataFrame):
    for name in ('times.ttf', 'msyh.ttc'):
        font_manager.fontManager.addfont(f'C:/Windows/Fonts/{name}')
    plt.rcParams.update({'font.family': ['Times New Roman', 'Microsoft YaHei', 'DejaVu Sans'],
                         'font.size': 10, 'axes.linewidth': .7, 'svg.fonttype': 'none',
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(13.2, 5.65))
    panels = fig.add_gridspec(1, 2, left=.125, right=.974, bottom=.205, top=.79, wspace=.37)
    for i, (target, label) in enumerate(inputs.TARGETS.items()):
        panel = panels[0, i].subgridspec(1, 2, width_ratios=[7, 1.05], wspace=.045)
        ax = fig.add_subplot(panel[0, 0])
        nums = fig.add_subplot(panel[0, 1], sharey=ax)
        data = plot_data.loc[plot_data.target.eq(target)].sort_values('weather_rank')
        color = COLORS[target]
        y = np.arange(len(data))
        for position, row in zip(y, data.itertuples(index=False)):
            ax.hlines(position, row.min, row.max, color=color, alpha=.60, lw=.85, zorder=2)
            ax.vlines([row.min, row.max], position - .075, position + .075, color=color, alpha=.60, lw=.7, zorder=2)
            ax.hlines(position, row.p05, row.p95, color=color, lw=2.05, zorder=3)
            ax.add_patch(Rectangle((row.p25, position - .225), row.p75 - row.p25, .45,
                                   edgecolor=color, facecolor='white', lw=1.05, zorder=4))
            ax.vlines(row.p50, position - .225, position + .225, color=color, lw=1.6, zorder=5)
            nums.text(.65, position, f'{row.mean_abs_contribution:.3f}', ha='right', va='center', fontsize=10.3)
        ax.set_yticks(y, data.label)
        ax.set_ylim(len(data) - .5, -.5)
        low = min(0, data['min'].min())
        high = max(0, data['max'].max())
        pad = .035 * (high - low)
        ax.set_xlim(low - pad, high + pad)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.axvline(0, color='#252525', lw=.9, ls=(0, (3, 3)), zorder=1)
        ax.grid(axis='x', color='#DADDE0', lw=.5)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0, pad=6)
        ax.tick_params(axis='x', length=3, width=.7)
        ax.set_xlabel('有符号贡献（原表浓度尺度）', labelpad=6)
        ax.set_title(f'({chr(97+i)}) {label}', color=color, loc='left', pad=10, fontsize=13, weight='bold')
        nums.set_xlim(0, 1)
        nums.set_axis_off()
        nums.set_title('平均绝对\n贡献', fontsize=8.8, loc='center', pad=7)

    fig.text(.125, .949, '长沙两种污染物的气象贡献摘要', weight='bold', fontsize=15.5)
    fig.text(.125, .908, '季节选路  |  每目标 24,974 条时间外站点日  |  21 个气象组按平均绝对贡献取前 10',
             fontsize=9.8, color='#42484E')
    handles = [Line2D([0], [0], color='#454545', lw=.85, label='最小值–最大值'),
               Line2D([0], [0], color='#454545', lw=2.05, label='P5–P95'),
               Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#454545', label='P25–P75'),
               Line2D([0], [0], marker='|', color='#454545', ls='none', markersize=8, label='中位数')]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.121, .081), ncol=4,
               frameon=False, borderaxespad=0, fontsize=9.1, columnspacing=1.6)
    fig.text(.125, .035, '各站点日的有符号组贡献为线性组件与树 SHAP 之和。正值表示该组相对所属年份和季节的模型基准上推预测值。',
             fontsize=9.05, color='#42484E')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-core', action='store_true', help='Read-only match to the final independent audit.')
    args = parser.parse_args()
    inputs.INPUT_HASHES.clear()
    tables, diagnostics = checked_inputs()
    if args.verify_core:
        print(json.dumps(check_core(tables), ensure_ascii=False))
        return

    summary = summarize(tables)
    plot_data = summary.loc[summary.weather_rank.le(10)].sort_values(['target', 'weather_rank'])
    assert len(summary) == 52 and len(plot_data) == 20
    figure = draw(plot_data)
    OUT.mkdir(parents=True, exist_ok=True)
    output_paths = [OUT / '双目标全部26组_幅度符号与分位数.csv', OUT / (STEM + '_绘图数值.csv'),
                    OUT / (STEM + '.png'), OUT / (STEM + '.svg')]
    summary.to_csv(output_paths[0], index=False, encoding='utf-8-sig', float_format='%.12g')
    plot_data.to_csv(output_paths[1], index=False, encoding='utf-8-sig', float_format='%.12g')
    figure.savefig(output_paths[2], dpi=450)
    figure.savefig(output_paths[3], metadata={'Date': None})
    plt.close(figure)
    for path, expected in inputs.INPUT_HASHES.items():
        if inputs.sha(Path(path)) != expected:
            raise ValueError(f'Input changed while plotting: {path}')
    metadata = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'script_sha256': inputs.sha(Path(__file__)),
                'shared_input_checks_sha256': inputs.sha(Path(inputs.__file__)),
                'route': ROUTE, 'fits_performed': 0,
                'station_days_each_target': 24974, 'weather_groups_ranked': 21,
                'denominator_groups': 26, 'displayed_weather_groups_each_target': 10,
                'quantity': 'linear component plus native tree SHAP, signed group sum at each station-day',
                'range': 'full sample minimum to maximum; no clipping, subsampling or value transformation',
                'tail_quantiles': [.05, .95], 'box_quantiles': [.25, .50, .75],
                'native_component_diagnostics': diagnostics, 'input_sha256': inputs.INPUT_HASHES,
                'output_sha256': {p.name: inputs.sha(p) for p in output_paths}}
    (OUT / MANIFEST).write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('SIGNED_CONTRIBUTION_SUMMARY_COMPLETE', OUT, json.dumps(diagnostics, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
