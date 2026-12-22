"""Fixed-concentration diagnostic, without changing case rules or date order."""
from pathlib import Path
import hashlib, json, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.analysis_libs'), str(ROOT / '.beijing_data_libs')]
import numpy as np
import pandas as pd

OUT = ROOT / 'outputs/beijing_analysis_20261116/cases'
SOURCE = ROOT / 'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'


def main():
    raw = pd.read_parquet(SOURCE)
    saved = pd.read_parquet(OUT / '北京全部站点逐日_个例条件与旗标.parquet')
    raw.Date = pd.to_datetime(raw.Date).dt.as_unit('ns')
    saved.Date = pd.to_datetime(saved.Date).dt.as_unit('ns')
    ref = saved[['Date', 'Site', 'valid_case_observation', 'primary_same_station_qualified', 'PM_P75', 'O3_P75_case']]
    df = raw.merge(ref, on=['Date', 'Site'], validate='one_to_one')
    assert len(df) == 127225
    # This intentionally uses strict >, as requested, rather than >=.
    df['PM25_fixed_above75'] = df.CPM.gt(75)
    df['O3MDA8_fixed_above160'] = df.CO3.gt(160)
    df['fixed_joint_above75_160'] = df.PM25_fixed_above75 & df.O3MDA8_fixed_above160
    df['relative_joint_P75'] = df.CPM.ge(df.PM_P75) & df.CO3.ge(df.O3_P75_case)
    finite_pair = np.isfinite(df[['CPM', 'CO3']]).all(axis=1)
    df['paired_target_valid_before_case_QC'] = df.valid_dual_target & finite_pair
    df['fixed_joint_case_QC'] = df.fixed_joint_above75_160 & df.valid_case_observation
    df['fixed_joint_source_valid'] = df.fixed_joint_above75_160 & df.paired_target_valid_before_case_QC
    assert df.valid_case_observation.sum() == 115889
    assert df.paired_target_valid_before_case_QC.sum() == 115891

    def save(frame, name):
        frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.17g')

    # Complete original station-day keys are preserved in the diagnostic table.
    fields = ['Date', 'Site', 'station_name', 'get_season', 'custom_year', 'CPM', 'CO3',
              'valid_PM25_target', 'valid_O3_target', 'valid_dual_target', 'source_ozone_extreme_review',
              'valid_case_observation', 'primary_same_station_qualified', 'PM_P75', 'O3_P75_case',
              'PM25_fixed_above75', 'O3MDA8_fixed_above160', 'fixed_joint_above75_160',
              'relative_joint_P75', 'paired_target_valid_before_case_QC', 'fixed_joint_case_QC', 'fixed_joint_source_valid']
    save(df[fields], '固定浓度联合高值诊断_全部站点日旗标.csv')
    df[fields].to_parquet(OUT / '固定浓度联合高值诊断_全部站点日旗标.parquet', index=False)
    df['absolute_joint_and_primary_qualified'] = df.fixed_joint_case_QC & df.primary_same_station_qualified
    df['relative_joint_case_QC'] = df.relative_joint_P75 & df.valid_case_observation
    df['PM_fixed_case_QC'] = df.PM25_fixed_above75 & df.valid_case_observation
    df['O3_fixed_case_QC'] = df.O3MDA8_fixed_above160 & df.valid_case_observation
    daily = df.groupby('Date', observed=True).agg(
        get_season=('get_season', 'first'), custom_year=('custom_year', 'first'),
        n_source_sites=('Site', 'size'), n_paired_valid_before_QC=('paired_target_valid_before_case_QC', 'sum'),
        n_case_QC_valid=('valid_case_observation', 'sum'),
        n_PM25_above75_case_QC=('PM_fixed_case_QC', 'sum'),
        n_O3MDA8_above160_case_QC=('O3_fixed_case_QC', 'sum'),
        n_fixed_joint_before_case_QC=('fixed_joint_source_valid', 'sum'),
        n_fixed_joint_case_QC=('fixed_joint_case_QC', 'sum'),
        n_relative_joint_P75_case_QC=('relative_joint_case_QC', 'sum'),
        n_primary_all_same_station_conditions=('primary_same_station_qualified', 'sum'),
        n_fixed_joint_within_primary_qualified=('absolute_joint_and_primary_qualified', 'sum'),
    ).reset_index()
    daily['fixed_joint_fraction_of_all_valid'] = daily.n_fixed_joint_case_QC / daily.n_case_QC_valid.replace(0, np.nan)
    daily['fixed_joint_fraction_within_primary_qualified'] = daily.n_fixed_joint_within_primary_qualified / daily.n_primary_all_same_station_conditions.replace(0, np.nan)
    daily['city_coverage_diagnostic_required_sites'] = np.maximum(3, np.ceil(.2 * daily.n_case_QC_valid)).astype(int)
    daily['fixed_joint_city_coverage_diagnostic'] = daily.n_case_QC_valid.ge(25) & daily.n_fixed_joint_case_QC.ge(daily.city_coverage_diagnostic_required_sites)
    daily['fixed_joint_city_coverage_diagnostic_APR_SEP'] = daily.fixed_joint_city_coverage_diagnostic & daily.Date.dt.month.between(4, 9)
    save(daily, '固定浓度联合高值诊断_全部城市日覆盖.csv')
    catalog = pd.read_csv(OUT / 'primary合格孤立单日_观测排序与诊断.csv', parse_dates=['Date'])
    case_days = catalog[['Date', 'event_id', 'observational_rank', 'recommended_single_day', 'recommended_rank', 'dominant_regime']].merge(daily, on='Date', validate='one_to_one')
    for row in case_days.itertuples(index=False):
        subset = df.loc[df.Date.eq(row.Date)]
        assert row.n_case_QC_valid == int(subset.valid_case_observation.sum())
        assert row.n_fixed_joint_case_QC == int((subset.valid_case_observation & subset.CPM.gt(75) & subset.CO3.gt(160)).sum())
        assert row.n_fixed_joint_within_primary_qualified == int((subset.primary_same_station_qualified & subset.CPM.gt(75) & subset.CO3.gt(160)).sum())
    save(case_days, '固定浓度联合高值诊断_4个合格单日覆盖.csv')
    case_station_days = df.loc[df.Date.isin(catalog.Date), fields].merge(catalog[['Date', 'event_id', 'recommended_single_day']], on='Date', validate='many_to_one')
    save(case_station_days, '固定浓度联合高值诊断_4个单日全站核对.csv')
    whole = {
        'source_station_days': len(df), 'source_dates': int(df.Date.nunique()),
        'valid_paired_source_station_days_before_case_QC': int(df.paired_target_valid_before_case_QC.sum()),
        'valid_paired_case_QC_station_days': int(df.valid_case_observation.sum()),
        'fixed_joint_station_days_before_case_QC': int(df.fixed_joint_source_valid.sum()),
        'fixed_joint_station_days_after_case_QC': int(df.fixed_joint_case_QC.sum()),
        'fixed_joint_fraction_of_case_QC_station_days': float(df.fixed_joint_case_QC.sum() / df.valid_case_observation.sum()),
        'source_review_rows_excluded_from_cases_only': int(df.source_ozone_extreme_review.sum()),
        'dates_with_at_least_one_fixed_joint_valid_site': int(daily.n_fixed_joint_case_QC.gt(0).sum()),
        'dates_with_at_least25_valid_sites': int(daily.n_case_QC_valid.ge(25).sum()),
        'fixed_joint_city_coverage_days_atleast25valid_20percent_min3': int(daily.fixed_joint_city_coverage_diagnostic.sum()),
        'fixed_joint_city_coverage_days_APR_SEP': int(daily.fixed_joint_city_coverage_diagnostic_APR_SEP.sum()),
        'all_primary_same_station_qualified_station_days': int(df.primary_same_station_qualified.sum()),
        'fixed_joint_within_all_primary_same_station_qualified_station_days': int(df.absolute_joint_and_primary_qualified.sum()),
        'concentration_rules': {'PM25_daily_ug_m3': '>75', 'O3_MDA8_ug_m3': '>160', 'same_station_day': True},
        'city_rule_is_descriptive_diagnostic_only': True,
        'primary_rules_changed': False, 'recommendation_order_changed': False,
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    }
    (OUT / '固定浓度联合高值诊断_全数据汇总.json').write_text(json.dumps(whole, ensure_ascii=False, indent=2), encoding='utf-8')
    save(pd.DataFrame([whole]), '固定浓度联合高值诊断_全数据汇总.csv')
    lines = ['# 固定浓度联合高值独立诊断', '',
             '此补充仅回答同一站点同一天是否同时满足PM₂.₅日均>75 μg/m³及O₃ MDA8>160 μg/m³。两项均采用严格大于，不采用大于等于；浓度阈值作为明确给定的固定值诊断，不替代原同站同季P75相对双高条件，也不改变原primary、单日候选及推荐排序。', '',
             f'全数据127225条原站点日，双目标有效115891条；沿用个例质量控制排除2条源数据极值复核记录后为115889条。固定浓度联合高值在源有效数据中为{whole["fixed_joint_station_days_before_case_QC"]}条，个例QC后为{whole["fixed_joint_station_days_after_case_QC"]}条（占全部QC合格双目标站点日{whole["fixed_joint_fraction_of_case_QC_station_days"]:.2%}）。', '',
             f'共有{whole["dates_with_at_least_one_fixed_joint_valid_site"]}个城市日至少1站固定浓度联合高值；使用描述性城市覆盖条件“至少25个有效双目标站，联合高值站数≥max(3,ceil(20%×有效站数))”时为{whole["fixed_joint_city_coverage_days_atleast25valid_20percent_min3"]}个城市日，其中4—9月{whole["fixed_joint_city_coverage_days_APR_SEP"]}日。这些是全时段浓度分布诊断，未加原primary气象条件，不能称为原primary候选数量。', '',
             '|候选单日|全部QC有效站|其中PM>75站|其中O₃>160站|固定浓度联合高值站/全部有效站|原同站全部条件合格站|其中固定浓度联合高值站|',
             '|---|---:|---:|---:|---|---:|---:|']
    for r in case_days.itertuples(index=False):
        lines.append(f'|{r.Date:%Y-%m-%d}|{r.n_case_QC_valid}|{r.n_PM25_above75_case_QC}|{r.n_O3MDA8_above160_case_QC}|{r.n_fixed_joint_case_QC}/{r.n_case_QC_valid} ({r.fixed_joint_fraction_of_all_valid:.1%})|{r.n_primary_all_same_station_conditions}|{r.n_fixed_joint_within_primary_qualified}|')
    lines += ['', '两个推荐日2023-06-15和2023-09-04，全部QC有效站中PM₂.₅>75 μg/m³的站数均为0，因此固定浓度联合高值站数也均为0；其14站、16站原同站全部条件合格子集中的固定浓度联合高值人数同样为0。这两个推荐日属于强O₃背景下同站同季相对双高候选，并非PM₂.₅与O₃同时超过这两个固定浓度值的复合污染个例。', '',
              '原primary中的“同站同季P75双高”表示相对于各站各季自身分布同时偏高；它与上述固定浓度联合高值不是同一概念。图题及正文写“气象条件下同站相对双高的单日候选”，固定浓度联合高值人数另列。', '',
              '表内“全部有效站”使用与原个例完全相同的双目标、气象完整性和源极值复核QC；“原同站全部条件合格站”为其子集。两种分母均清楚列出，未将全市污染物分别达到高值的不同站误计为同站联合高值。全量站点日旗标、城市日覆盖表及4日全站核对表均可逐行复算。', '']
    (OUT / '固定浓度联合高值诊断_说明.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(whole, ensure_ascii=False))
    print(case_days[['Date', 'n_case_QC_valid', 'n_PM25_above75_case_QC', 'n_O3MDA8_above160_case_QC', 'n_fixed_joint_case_QC', 'n_primary_all_same_station_conditions', 'n_fixed_joint_within_primary_qualified']].to_json(orient='records', date_format='iso'))


if __name__ == '__main__':
    main()
