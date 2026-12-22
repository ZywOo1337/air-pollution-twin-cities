"""Rank sensitivity of saved v3 contributions under date weighting and year deletion.

This is a read-only consumer of all 14 completed Changsha outer-year folds.
It uses saved signed group contributions; no model import, inference, or fit.
``--check-inputs`` checks availability without writing results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.analysis_libs').is_dir():
    sys.path.insert(0, str(ROOT / '.analysis_libs'))

import numpy as np
import pandas as pd

BASE = ROOT / 'outputs/changsha_optimization_20261112'
MAIN = BASE / '模型训练'
FIGURES = BASE / '论文图_v3'
OUT = BASE / '解释排序稳健性_v3'
SOURCE = ROOT / 'outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv'
PROTOCOL = MAIN / '运行协议.json'
MAIN_META = MAIN / '优化训练计算元数据.json'
FIG_META = FIGURES / '论文图_v3_总元数据.json'
FIG_NUMBERS = FIGURES / '新OOF_原生26组贡献_逐目标路线气象类.csv'
YEARS = list(range(2018, 2025))
TARGETS = {'CPM': 'PM₂.₅', 'CO3': 'O₃'}
ROUTES = {'global': '全年选路', 'season_gate': '季节选路'}
WEIGHTING = {'station_day': '站点日等权', 'date': '类内日期等权'}
REGIMES = [f'{season}-C{i}' for season, count in [('SPR', 3), ('SUM', 2), ('AUT', 3), ('WIN', 3)]
           for i in range(1, count + 1)]
KEYS = ['source_excel_row', 'Site', 'Date']
CONTEXT = ['custom_year', 'get_season', 'Regime_code']
WEATHER = [
    '近地面风速', '近地面风向', '高空风速', '高空风向', '气温', '边界层高度',
    '相对湿度', '海平面气压', '太阳辐射', '总云量', '降水', '前期相对湿度',
    '前期边界层高度', '前期气温', '前期太阳辐射', '前期降水', '通风耦合代理',
    '温湿耦合代理', '前期近地面风速', '前期七日降水', '前期七日太阳辐射',
]
CONTROLS = ['年内季节周期', '长期时间趋势', '春节相位', '周内周期', '站点']
GROUPS = WEATHER + CONTROLS
SPEC = 'weather_history_physics_calendar49'
INPUT_HASHES: dict[str, str] = {}


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def track(path: Path, expected: str | None = None) -> Path:
    path = path.resolve()
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError(f'Checksum differs: {path}')
    prior = INPUT_HASHES.setdefault(str(path), digest)
    if prior != digest:
        raise ValueError(f'Input changed while reading: {path}')
    return path


def read_json(path: Path, expected: str | None = None) -> dict:
    return json.loads(track(path, expected).read_text(encoding='utf-8-sig'))


def read_csv(path: Path, expected: str | None = None, *, dates: bool = True) -> pd.DataFrame:
    return pd.read_csv(track(path, expected), float_precision='round_trip', parse_dates=['Date'] if dates else None)


def fold_folder(year: int, target: str) -> Path:
    return MAIN / '逐外年' / str(year) / target


def status() -> dict:
    missing = [f'{year}/{target}' for target in TARGETS for year in YEARS
               if not (fold_folder(year, target) / '完成校验.json').is_file()]
    return {'sealed_folds': 14 - len(missing), 'missing_folds': missing,
            'main_aggregate_present': MAIN_META.is_file(), 'figure_manifest_present': FIG_META.is_file(),
            'ready': not missing and MAIN_META.is_file()}


def assert_keys(frame: pd.DataFrame, reference: pd.DataFrame) -> None:
    if frame.duplicated(KEYS).any() or len(frame) != len(reference):
        raise ValueError('Expected unique, complete source station-day keys.')
    pd.testing.assert_frame_equal(frame[KEYS + CONTEXT].reset_index(drop=True),
                                  reference[KEYS + CONTEXT].reset_index(drop=True), check_exact=True)


def load_reference(protocol: dict, metadata: dict) -> pd.DataFrame:
    track(SOURCE, protocol['source_sha256'])
    if metadata['source_sha256'] != protocol['source_sha256']:
        raise ValueError('Producer metadata points to another source.')
    source = read_csv(SOURCE).sort_values(['Date', 'Site'], kind='stable').reset_index(drop=True)
    if (len(source) != 35646 or source.Site.nunique() != 10 or source.duplicated(['Site', 'Date']).any()
            or source.source_excel_row.duplicated().any() or set(source.Regime_code) != set(REGIMES)):
        raise ValueError('Full Changsha source station-day contract differs.')
    reference = source.loc[source.custom_year.isin(YEARS)].reset_index(drop=True)
    if len(reference) != 24974 or set(reference.custom_year) != set(YEARS):
        raise ValueError('Expected 24,974 common held-out station-day keys across seven years.')
    return reference


def load_saved_contributions() -> tuple[pd.DataFrame, dict, list[dict]]:
    availability = status()
    if not availability['ready']:
        raise RuntimeError(f'Wait for the 14 sealed main folds and completed aggregation: {availability}')
    protocol = read_json(PROTOCOL)
    metadata = read_json(MAIN_META)
    signature = protocol['signature']
    if (metadata['signature'] != signature or metadata['completed_folds'] != 14
            or metadata['source_rows'] != 35646 or metadata['OOF_records_each_target'] != 24974):
        raise ValueError('Final producer metadata is incomplete or belongs to another protocol.')
    track(ROOT / 'analysis/train_changsha_weather_optimization_v3.py', protocol['script_sha256_at_start'])
    reference = load_reference(protocol, metadata)
    provenance, result = [], []
    for target in TARGETS:
        feature_setting = protocol['configurations'][target + '__' + SPEC]
        if set(feature_setting['groups']) != set(GROUPS) or len(feature_setting['features']) != 49:
            raise ValueError('Unexpected saved feature-group contract.')
        routes = {route: [] for route in ROUTES}
        for year in YEARS:
            folder = fold_folder(year, target)
            fold = folder / '完成校验.json'
            fold_digest = metadata['fold_checkpoint_sha256'][f'{year}/{target}']
            checkpoint = read_json(fold, fold_digest)
            year_reference = reference.loc[reference.custom_year.eq(year)].reset_index(drop=True)
            if (checkpoint['signature'] != signature or checkpoint['outer_year'] != year
                    or checkpoint['target'] != target or checkpoint['spec'] != SPEC
                    or checkpoint['n_test'] != len(year_reference)):
                raise ValueError(f'Fold seal identity does not match: {fold}')
            artifacts = checkpoint['artifact_sha256']
            model_digests = {name: digest for name, digest in artifacts.items()
                             if Path(name).parent.name == 'models'}
            if not model_digests:
                raise ValueError(f'No model fingerprint in sealed fold: {fold}')
            for name, digest in model_digests.items():
                track(folder / name, digest)
            prediction = read_csv(folder / 'OOF预测.csv', artifacts['OOF预测.csv'])
            assert_keys(prediction, year_reference)
            contribution_digests = {}
            for route in ROUTES:
                name = f'OOF_可加解释_{route}.csv'
                frame = read_csv(folder / name, artifacts[name])
                assert_keys(frame, year_reference)
                if (not frame.target.eq(target).all() or not frame.strategy.eq(route).all()
                        or not frame.outer_year.eq(year).all() or not frame.spec.eq(SPEC).all()
                        or not frame.pipeline_id.eq(prediction[f'route_{route}']).all()):
                    raise ValueError(f'Contribution target, year, or model route differs: {folder / name}')
                np.testing.assert_allclose(frame.target_value, year_reference[target], rtol=0, atol=1e-7)
                np.testing.assert_allclose(frame.prediction, prediction[f'pred_{route}'], rtol=0, atol=1e-6)
                arrays = {prefix: frame[[f'{prefix}::{group}' for group in GROUPS]].to_numpy(float)
                          for prefix in ['group', 'linear', 'tree']}
                if not all(np.isfinite(array).all() for array in arrays.values()):
                    raise ValueError(f'Nonfinite contribution: {folder / name}')
                np.testing.assert_allclose(arrays['group'], arrays['linear'] + arrays['tree'], rtol=0, atol=.003)
                np.testing.assert_allclose(arrays['group'].sum(axis=1) + frame.linear_bias + frame.tree_bias,
                                           frame.prediction, rtol=0, atol=.003)
                routes[route].append(frame)
                contribution_digests[route] = artifacts[name]
            provenance.append({'year': year, 'target': target, 'n_station_days': len(year_reference),
                               'checkpoint_path': str(fold), 'checkpoint_sha256': fold_digest,
                               'prediction_sha256': artifacts['OOF预测.csv'],
                               'contributions_sha256': contribution_digests, 'models_sha256': model_digests})
        for route, pieces in routes.items():
            combined = pd.concat(pieces, ignore_index=True)
            assert_keys(combined, reference)
            name = f'OOF_可加解释_{target}__{route}.csv'
            saved = read_csv(MAIN / name, metadata['output_sha256'][name])
            pd.testing.assert_frame_equal(combined, saved, check_dtype=False, check_exact=True)
            result.append(combined)
    return pd.concat(result, ignore_index=True), protocol, provenance


def ranked(values: pd.Series, info: dict, weighting: str) -> list[dict]:
    denominator = float(values.sum())
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError('Contribution denominator must be positive.')
    ordered = values.loc[WEATHER].sort_values(ascending=False, kind='stable')
    ranks = {group: rank for rank, group in enumerate(ordered.index, start=1)}
    ties = ordered.rank(ascending=False, method='min').astype(int)
    return [{**info, 'weighting': weighting, 'feature_group': group, 'weather_rank': ranks.get(group),
             'weather_tie_rank': int(ties[group]) if group in ranks else None,
             'mean_abs_combined_component': float(values[group]),
             'share_of_all_26_groups_pct': 100 * float(values[group]) / denominator}
            for group in GROUPS]


def calculate(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_rankings, summary, omissions = [], [], []
    group_columns = {f'group::{group}': group for group in GROUPS}
    for (target, route, code), part in frame.groupby(['target', 'strategy', 'Regime_code'], sort=False):
        info = {'target': target, 'strategy': route, 'Regime_code': code}
        values = part[list(group_columns)].abs().rename(columns=group_columns)
        by_date = values.groupby(part.Date, sort=False).mean()
        date_year = part.groupby('Date', sort=False).custom_year.first()
        if not part.groupby('Date').custom_year.nunique().eq(1).all():
            raise ValueError(f'Calendar date maps to more than one held-out year: {code}')
        valid_years = set(part.custom_year)
        full_rankings = {}
        for weighting, rows in [('station_day', values), ('date', by_date)]:
            year_index = part.custom_year if weighting == 'station_day' else date_year
            all_rows = ranked(rows.mean(), {**info, 'omitted_outer_year': 'ALL',
                                            'n_records': len(part), 'n_dates': len(by_date)}, weighting)
            all_rankings.extend(all_rows)
            top = sorted([row for row in all_rows if row['weather_rank'] in (1, 2, 3)],
                         key=lambda row: row['weather_rank'])
            top_groups = [row['feature_group'] for row in top]
            full_rankings[weighting] = top_groups
            counts = {'top1_retained': 0, 'top3_set_retained': 0, 'top3_order_retained': 0,
                      'top1_still_top3': 0, 'minimum_top3_overlap': 3, 'n_evaluable': 0}
            for year in YEARS:
                kept = part.custom_year.ne(year)
                status = {'omitted_year_present_in_class': year in valid_years,
                          'n_removed_records': int((~kept).sum()), 'n_removed_dates': int(date_year.eq(year).sum()),
                          'n_records': int(kept.sum()), 'n_dates': int(date_year.ne(year).sum())}
                if status['n_records'] == 0:
                    omissions.append({**info, 'weighting': weighting, 'omitted_outer_year': year, **status})
                    continue
                result = ranked(rows.loc[year_index.ne(year)].mean(),
                                {**info, 'omitted_outer_year': year, 'n_records': status['n_records'],
                                 'n_dates': status['n_dates']}, weighting)
                all_rankings.extend(result)
                omitted_top = sorted([row for row in result if row['weather_rank'] in (1, 2, 3)],
                                     key=lambda row: row['weather_rank'])
                groups = [row['feature_group'] for row in omitted_top]
                overlap = len(set(groups) & set(top_groups))
                checks = {'top1_retained': groups[0] == top_groups[0], 'top3_set_retained': overlap == 3,
                          'top3_order_retained': groups == top_groups, 'top1_still_top3': top_groups[0] in groups}
                omissions.append({**info, 'weighting': weighting, 'omitted_outer_year': year, **status, **checks,
                                  'top3_overlap_n': overlap, 'top1_group': groups[0],
                                  'top2_group': groups[1], 'top3_group': groups[2],
                                  'top1_top2_gap_percentage_points': omitted_top[0]['share_of_all_26_groups_pct']
                                  - omitted_top[1]['share_of_all_26_groups_pct']})
                if year in valid_years:
                    for label, matches in checks.items():
                        counts[label] += int(matches)
                    counts['n_evaluable'] += 1
                    counts['minimum_top3_overlap'] = min(overlap, counts['minimum_top3_overlap'])
            summary.append({**info, 'weighting': weighting, 'n_records': len(part), 'n_dates': len(by_date),
                            'n_outer_years_with_class': len(valid_years), 'top1_group': top_groups[0],
                            'top2_group': top_groups[1], 'top3_group': top_groups[2],
                            'top1_share_of_all_26_groups_pct': top[0]['share_of_all_26_groups_pct'],
                            'top1_top2_gap_percentage_points': top[0]['share_of_all_26_groups_pct']
                            - top[1]['share_of_all_26_groups_pct'],
                            'top1_top2_gap_original_concentration_scale': top[0]['mean_abs_combined_component']
                            - top[1]['mean_abs_combined_component'],
                            'top1_exact_tie_n': sum(row['weather_tie_rank'] == 1 for row in all_rows),
                            **{f'leave_one_year_{key}': value for key, value in counts.items()}})
        for row in summary[-len(WEIGHTING):]:
            row['top1_agrees_between_weightings'] = full_rankings['station_day'][0] == full_rankings['date'][0]
            row['top3_overlap_between_weightings_n'] = len(set(full_rankings['station_day']) & set(full_rankings['date']))
    summary_table = pd.DataFrame(summary)
    route_comparison = []
    for (target, code, weighting), part in summary_table.groupby(['target', 'Regime_code', 'weighting'], sort=False):
        by_route = part.set_index('strategy')
        global_top = by_route.loc['global', ['top1_group', 'top2_group', 'top3_group']].tolist()
        season_top = by_route.loc['season_gate', ['top1_group', 'top2_group', 'top3_group']].tolist()
        route_comparison.append({'target': target, 'Regime_code': code, 'weighting': weighting,
                                 'global_top1': global_top[0], 'season_gate_top1': season_top[0],
                                 'top1_agrees_between_routes': global_top[0] == season_top[0],
                                 'top3_overlap_between_routes_n': len(set(global_top) & set(season_top)),
                                 'global_top1_top2_gap_percentage_points': by_route.loc['global', 'top1_top2_gap_percentage_points'],
                                 'season_gate_top1_top2_gap_percentage_points': by_route.loc['season_gate', 'top1_top2_gap_percentage_points']})
    rankings = pd.DataFrame(all_rankings)
    if len(summary_table) != 88 or len(route_comparison) != 44 or len(omissions) != 616:
        raise ValueError('Expected both targets, both routes, all 11 classes, and all seven omissions.')
    return summary_table, pd.DataFrame(omissions), rankings, pd.DataFrame(route_comparison)


def figure_comparison(rankings: pd.DataFrame) -> dict:
    if not FIG_META.is_file():
        return {'status': 'figure_manifest_pending',
                'source_crosscheck': 'Four main contribution aggregates match the 28 sealed fold tables exactly.'}
    manifest = read_json(FIG_META)
    figures = read_csv(FIG_NUMBERS, manifest['output_sha256'][FIG_NUMBERS.name], dates=False)
    compare_keys = ['target', 'strategy', 'Regime_code', 'feature_group']
    metrics = ['n_records', 'n_dates', 'mean_abs_combined_component', 'share_of_all_26_groups_pct']
    baseline = rankings.loc[rankings.weighting.eq('station_day') & rankings.omitted_outer_year.eq('ALL')]
    merged = baseline[compare_keys + metrics].merge(figures[compare_keys + metrics], on=compare_keys,
                                                    validate='one_to_one', suffixes=('_ours', '_fig'))
    if manifest['status'] != 'complete' or len(merged) != 1144 or len(figures) != len(merged):
        raise ValueError('Final figure does not cover the same full 26-group contribution cells.')
    error = {}
    for metric in metrics:
        left, right = merged[f'{metric}_ours'], merged[f'{metric}_fig']
        np.testing.assert_allclose(left, right, rtol=0, atol=1e-8)
        error[metric] = float((left - right).abs().max())
    return {'status': 'compared', 'matched_cells': len(merged), 'max_abs_differences': error,
            'figure_csv_sha256': sha(FIG_NUMBERS), 'figure_manifest_sha256': sha(FIG_META)}


def write_notes(summary: pd.DataFrame, comparisons: pd.DataFrame, fig_check: dict) -> str:
    lines = ['# 长沙气象类别内的贡献排序复核', '',
             '每个目标纳入同一批24,974条时间外站点日。排序使用各站点日的组贡献绝对值，'
             '只对21个气象变量组排名，图中占比沿用全部26组作分母。', '',
             '日期等权先在同一气象类别内计算每日站点贡献的平均值，再对日期取等权平均。'
             '留一年检验逐次移除一个外测研究年的贡献记录，并在其余年份重新排名。模型和已保存贡献值均沿用原结果。', '']
    for target, name in TARGETS.items():
        for route, label in ROUTES.items():
            rows = summary.loc[summary.target.eq(target) & summary.strategy.eq(route) & summary.weighting.eq('station_day')]
            weight_count = int(rows.top1_agrees_between_weightings.sum())
            year_count = int(rows.leave_one_year_top1_retained.eq(rows.leave_one_year_n_evaluable).sum())
            top3_count = int(rows.leave_one_year_top3_set_retained.eq(rows.leave_one_year_n_evaluable).sum())
            lines.append(f'- {name}（{label}）切换为日期等权后，{weight_count}/11类的首位变量组保持一致。'
                         f'逐次移除一个外测年时，{year_count}/11类首位始终一致，{top3_count}/11类的前三名成员始终一致。')
        routes = comparisons.loc[comparisons.target.eq(target) & comparisons.weighting.eq('station_day')]
        lines.append(f'- {name}在站点日等权下，全年选路与季节选路的首位变量组有'
                     f'{int(routes.top1_agrees_between_routes.sum())}/11类相同。')
    lines += ['', '首位和第二位贡献占比越接近，排序互换时越应结合具体差距阅读。'
               '逐年留出和权重切换的结果见各类明细。', '']
    if fig_check['status'] == 'compared':
        lines.append(f'站点日等权结果与论文图的{fig_check["matched_cells"]:,}个贡献单元逐一核对一致。')
    return '\n'.join(lines) + '\n'


def run() -> None:
    INPUT_HASHES.clear()
    frame, protocol, provenance = load_saved_contributions()
    summary, omissions, rankings, comparison = calculate(frame)
    fig_check = figure_comparison(rankings)
    for path, digest in INPUT_HASHES.items():
        if sha(Path(path)) != digest:
            raise ValueError(f'Input changed before publication: {path}')
    OUT.mkdir(parents=True, exist_ok=True)
    output_tables = {'各气象类_权重与留一年排序汇总.csv': summary, '逐一移除外测年_排序与保留明细.csv': omissions,
                     '全部26组_完整样本与留一年贡献排名.csv': rankings, '全年与季节选路_排序一致性.csv': comparison}
    names = list(output_tables)
    for name, table in output_tables.items():
        table.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.12g')
    notes = '排序稳健性结果说明.md'
    (OUT / notes).write_text(write_notes(summary, comparison, fig_check), encoding='utf-8')
    names.append(notes)
    manifest = {'status': 'complete', 'script_sha256': sha(Path(__file__)), 'new_model_fits': 0,
                'source_rows': 35646, 'common_OOF_keys_each_target': 24974, 'producer_signature': protocol['signature'],
                'folds': provenance, 'ranked_weather_groups': WEATHER, 'denominator_groups': GROUPS,
                'absolute_group_statistic': 'mean(abs(signed linear component + signed native tree SHAP))',
                'weighting': WEIGHTING, 'outer_years_omitted_one_at_a_time': YEARS,
                'tie_order': 'fixed WEATHER order for exact ties; tie ranks and count also exported',
                'figure_numeric_comparison': fig_check, 'inputs_sha256': INPUT_HASHES,
                'output_sha256': {name: sha(OUT / name) for name in names}}
    (OUT / '解释排序稳健性_v3_元数据.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('CHANGSHA_ATTRIBUTION_STABILITY_COMPLETE', OUT, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='Report availability without writing any results.')
    args = parser.parse_args()
    if args.check_inputs:
        print(json.dumps(status(), ensure_ascii=False))
    else:
        run()
