"""Summarize the full global model within fixed seasonal weather regimes."""

import argparse
import hashlib
import json
from pathlib import Path

from model_changsha_pm25_ozone import OUT as MODEL_DIR, ROOT, SEASONS, SOURCE, write_csv
from report_changsha_full_data import read_inputs
from report_changsha_shap_comparison import OUT as GRID_DIR, summarize_cells
from shap_zero_crossing import zero_crossing_diagnostics

import numpy as np
import pandas as pd


FULL_DIR = ROOT / 'outputs' / 'changsha_shap_full_bootstrap_20261107'
OUT = ROOT / 'outputs' / 'changsha_cluster_linked_shap_20261107'
FEATURES = ['Day_RH', 'CO3', 'ws10', 'Day_BLH']
STAT_COLUMNS = ['Wind_speed', 'Day_BLH', 'Day_RH', 'CPM', 'CO3']
NON_WEATHER = ['年内季节周期', '长期时间趋势', '站点']
SHAP_KEYS = ['source_excel_row', 'Site', 'Date', 'get_season', 'CO3', 'Day_RH', '基准预测']
GROUP_KEYS = ['season', 'Regime_code', 'Kmeans_cluster']


def profiles(data):
    rows = []
    for season in SEASONS:
        seasonal = data.loc[data.get_season.eq(season)]
        for cluster, group in seasonal.groupby('Kmeans_cluster', sort=True):
            row = {
                'season': season, 'Regime_code': group.Regime_code.iloc[0],
                'Kmeans_cluster': int(cluster), 'Regime_description': group.Regime_description.iloc[0],
                'n_records': len(group), 'n_dates': group.Date.nunique(),
                'n_sites': group.Site.nunique(), 'season_n_records': len(seasonal),
                'record_share_in_season': len(group) / len(seasonal),
                'n_weather_vectors_within_dates': len(group.drop_duplicates(
                    ['Date', 'Wind_speed', 'Wind_from_deg', 'Day_BLH']
                )),
            }
            for column in STAT_COLUMNS:
                values = group[column].to_numpy(dtype=float)
                quantiles = np.quantile(values, [0, .05, .25, .5, .75, .95, 1])
                row.update({f'{column}_{name}': value for name, value in zip(
                    ['min', 'P05', 'Q1', 'median', 'Q3', 'P95', 'max'], quantiles
                )})
                row[f'{column}_mean'] = values.mean()
                row[f'{column}_std'] = values.std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows)


def shap_importance(data, shap, summary):
    features = shap.drop(columns=SHAP_KEYS).columns.tolist()
    if len(features) != 15:
        raise ValueError('Expected 15 grouped ordinary SHAP features')
    rows = []
    for group in summary.to_dict('records'):
        mask = data.Regime_code.eq(group['Regime_code'])
        values = shap.loc[mask, features]
        magnitudes = values.abs().mean()
        full_order = magnitudes.sort_values(ascending=False, kind='stable').index.tolist()
        weather_order = [name for name in full_order if name not in NON_WEATHER]
        if len(weather_order) != 12:
            raise ValueError('Expected 12 weather-plus-ozone SHAP groups')
        for feature in full_order:
            rows.append({
                **{key: group[key] for key in GROUP_KEYS},
                'n_records': group['n_records'], 'n_dates': group['n_dates'],
                'feature': feature, 'mean_SHAP': values[feature].mean(),
                'mean_abs_SHAP': magnitudes[feature], 'median_SHAP': values[feature].median(),
                'rank_all_15': full_order.index(feature) + 1,
                'rank_weather_o3': weather_order.index(feature) + 1 if feature in weather_order else np.nan,
            })
    return pd.DataFrame(rows)


def sensitivity(candidates):
    rows = []
    original = candidates.loc[candidates.n_bins.eq(20) & candidates.threshold.notna()]
    original = original.loc[original.feature.isin(['CO3', 'Day_RH'])]
    for point in original.to_dict('records'):
        for count in [15, 25]:
            same = candidates.loc[
                candidates.Regime_code.eq(point['Regime_code'])
                & candidates.effect.eq(point['effect']) & candidates.feature.eq(point['feature'])
                & candidates.n_bins.eq(count) & candidates.anchor_id_20.eq(point['candidate_id'])
            ]
            match = same.iloc[0] if len(same) == 1 else None
            rows.append({
                **{key: point[key] for key in [*GROUP_KEYS, 'effect', 'feature']},
                'candidate_id_20': point['candidate_id'], 'direction': point['direction'],
                'point_20': point['threshold'], 'reportable_20': point['reportable'],
                'matched_20': point['matched'], 'alternative_bins': count,
                'linked_baseline_roots': len(same),
                'alternative_point': match.threshold if match is not None else np.nan,
                'alternative_matched': match.matched if match is not None else np.nan,
                'alternative_match_fraction': match.match_fraction if match is not None else np.nan,
                'alternative_reportable': bool(match.reportable) if match is not None else False,
            })
    return pd.DataFrame(rows)


def run(full_dir, model_dir, grid_dir, source, out):
    data, shap, pairs, arrays, bootstrap = read_inputs(full_dir, model_dir, source)
    class_columns = ['get_season', 'Kmeans_cluster', 'Regime_code', 'Regime_description']
    if data[class_columns].isna().any().any() or data.Regime_code.nunique() != 11:
        raise ValueError('Expected complete original labels for all 11 seasonal weather regimes')
    if (data.groupby('Regime_code').get_season.nunique().ne(1).any()
            or data.groupby('Regime_code').Kmeans_cluster.nunique().ne(1).any()
            or data.groupby(['get_season', 'Kmeans_cluster']).Regime_code.nunique().ne(1).any()):
        raise ValueError('Seasonal class codes do not map uniquely to the original labels')
    out.mkdir(parents=True, exist_ok=True)
    grid_meta = json.loads((grid_dir / '分箱与图件元数据.json').read_text(encoding='utf-8'))
    if grid_meta['source_sha256'] != bootstrap['source_sha256']:
        raise ValueError('Interaction bin definitions refer to a different source table')
    cuts = grid_meta['cuts']
    summary = profiles(data)
    importance = shap_importance(data, shap, summary)
    pair_groups = []
    pairs = pairs.copy()
    pairs['Regime_code'] = data.Regime_code
    for group in summary.to_dict('records'):
        cells = summarize_cells(
            pairs.loc[pairs.Regime_code.eq(group['Regime_code'])], np.asarray(cuts['Day_RH']),
            np.asarray(cuts['CO3']), models=['weather_o3']
        )
        cells = cells.loc[cells.season.eq(group['season'])].assign(
            Regime_code=group['Regime_code'], Kmeans_cluster=group['Kmeans_cluster']
        )
        if len(cells) != 25 or cells.n_station_days.sum() != group['n_records']:
            raise ValueError('Regime heatmap bins do not cover every original record')
        pair_groups.append(cells)
    heatmaps = pd.concat(pair_groups, ignore_index=True)
    tables = {
        '类别样本与变量统计.csv': summary,
        '分类普通SHAP重要性.csv': importance,
        '分类湿度臭氧配对热图.csv': heatmaps,
    }
    for name, table in tables.items():
        write_csv(table, out / name)
    print('REGIME_PROFILES_RANKS_CELLS_READY', len(summary), len(importance), len(heatmaps), flush=True)

    destinations = [[], [], [], []]
    for group in summary.to_dict('records'):
        mask = data.Regime_code.eq(group['Regime_code']).to_numpy()
        part = data.loc[mask].reset_index(drop=True)
        seasonal = data.loc[data.get_season.eq(group['season'])]
        for effect in ['main', 'total']:
            for index, feature in enumerate(FEATURES):
                column = 'Wind_speed' if feature == 'ws10' else feature
                reference = None
                for count in ([20, 15, 25] if feature in ['CO3', 'Day_RH'] else [20]):
                    result = zero_crossing_diagnostics(
                        seasonal[column].to_numpy(), part, part[column].to_numpy(),
                        arrays['baseline_' + effect][mask, index],
                        arrays['bootstrap_' + effect][:, mask, index],
                        n_bins=count, min_records=30, min_dates=10, min_match_fraction=.8,
                        reference_windows=reference,
                    )
                    if count == 20:
                        reference = result[1]
                    labels = {
                        **{key: group[key] for key in GROUP_KEYS},
                        'effect': effect, 'feature': feature, 'n_bins': count,
                    }
                    for destination, frame in zip(destinations, result):
                        destination.append(frame.assign(**labels))
        print('REGIME_CURVES_FINISHED', group['Regime_code'], group['n_records'], group['n_dates'], flush=True)
    knots, candidates, matches, draws = [pd.concat(frames, ignore_index=True) for frames in destinations]
    support = knots.groupby([*GROUP_KEYS, 'effect', 'feature', 'n_bins'], sort=False).agg(
        effective_bins=('bin', 'size'), supported_bins=('supported', 'sum'),
        covered_records=('n_records', 'sum')
    ).reset_index()
    tables.update({
        '分类分箱曲线.csv': knots, '分类过零点.csv': candidates,
        '分类逐次根匹配.csv': matches, '分类逐次过零诊断.csv': draws,
        '分类分箱敏感性.csv': sensitivity(candidates), '分类曲线支持度.csv': support,
    })
    for name, table in tables.items():
        write_csv(table, out / name)
    metadata = {
        'source': str(source.resolve()), 'source_sha256': bootstrap['source_sha256'],
        'full_bootstrap': str((full_dir / 'bootstrap_shap.npz').resolve()),
        'full_bootstrap_sha256': bootstrap['output_sha256'],
        'global_model': bootstrap['artifacts']['full_model'],
        'global_model_sha256': bootstrap['baseline']['artifact_hashes']['full_model'],
        'records': len(data), 'sites': data.Site.nunique(), 'dates': data.Date.nunique(),
        'regimes': len(summary), 'group_keys': GROUP_KEYS,
        'grouping': 'Original seasonal K-means assignments retained for all reference records.',
        'model_scope': 'One full global model and its original 100 global block-bootstrap refits. '
                       'SHAP curves are aggregated within fixed seasonal regime subsets.',
        'repeats': 100, 'block_days': 14, 'refit_within_regime': False, 'recluster_bootstrap': False,
        'feature_order': FEATURES, 'effects': ['main', 'total'], 'primary_bins': 20,
        'bin_reference': 'For each feature, use all original records from that season for common '
                         'quantile cuts across its regimes. Cuts and regime masks stay fixed in all 100 refits.',
        'sensitivity_bins': [15, 25], 'sensitivity_features': ['Day_RH', 'CO3'],
        'matching': '20-bin windows retained for 15/25 bins. Require a unique crossing with the same direction.',
        'min_records_per_bin': 30, 'min_dates_per_bin': 10,
        'min_matches_for_conditional_interval': 80, 'interval_quantiles': [.025, .975],
        'ordinary_SHAP_groups': 15, 'weather_ozone_groups': 12, 'excluded_weather_rank_groups': NON_WEATHER,
        'interaction_cuts': cuts, 'interaction_cut_source': str((grid_dir / '分箱与图件元数据.json').resolve()),
        'interaction_cut_source_sha256': hashlib.sha256((grid_dir / '分箱与图件元数据.json').read_bytes()).hexdigest(),
        'curve_scope': 'Within-regime reference records are fixed. Bootstrap bands describe '
                       'global-model refitting uncertainty conditional on these records and original class labels.',
        'output_sha256': {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in tables},
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / '分类SHAP计算元数据.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('REGIME_SHAP_COMPLETE', str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-dir', type=Path, default=FULL_DIR)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--grid-dir', type=Path, default=GRID_DIR)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.full_dir, args.model_dir, args.grid_dir, args.source, args.out)
