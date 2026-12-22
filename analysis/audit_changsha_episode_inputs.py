"""Audit the untouched Changsha workbook and labeled records for episode screening."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from model_changsha_pm25_ozone import ROOT, SOURCE, SEASONS, write_csv

import numpy as np
import openpyxl
import pandas as pd


EXCEL = Path(r'E:\Wechatfiles\xwechat_files\LOCAL_USER\msg\file\2026-11\CS_airmet_new_PMMDA8CONO2SO2.xlsx')
OUT = ROOT / 'outputs' / 'changsha_episode_analysis_20261108' / '质控'
CLUSTER_META = ROOT / 'outputs' / 'changsha_kmeans_for_advisor_annotated_20261106' / '分析与制图元数据.json'
MODEL_META = ROOT / 'outputs' / 'changsha_pm25_ozone_model_20261106' / '建模元数据.json'
DAY_WEATHER = [
    'Day_T2m', 'Day_BLH', 'Day_RH', 'Day_SLP', 'Day_SSR', 'Day_TCC',
    'Day_U10', 'Day_V10', 'Day_U500', 'Day_V500', 'Day_TP',
]
DATE_WEATHER = ['Day_T2m', 'Day_BLH', 'Day_RH', 'Day_SSR', 'Wind_speed']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workbook_metadata(path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=False)
    properties = workbook.properties
    headers = [
        {'cell': getattr(cell, 'coordinate', None), 'value': cell.value,
         'number_format': getattr(cell, 'number_format', None)}
        for cell in next(workbook.active.iter_rows())
    ]
    metadata = {
        'sheets': [{'name': sheet.title, 'rows_including_header': sheet.max_row,
                    'columns': sheet.max_column} for sheet in workbook],
        'properties': {name: getattr(properties, name) for name in [
            'creator', 'title', 'subject', 'description', 'keywords', 'created', 'modified'
        ]},
        'defined_names': list(workbook.defined_names),
        'headers': headers,
    }
    workbook.close()
    with ZipFile(path) as archive:
        metadata['comment_custom_or_external_parts'] = [
            name for name in archive.namelist()
            if any(token in name.lower() for token in ['comments', 'custom', 'externallinks'])
        ]
        styles = ET.fromstring(archive.read('xl/styles.xml'))
        metadata['custom_number_formats'] = [
            node.attrib for node in styles.iter() if node.tag.endswith('}numFmt')
        ]
        metadata['formula_count'] = sum(
            len(re.findall(rb'<f(?:\s|>)', archive.read(name)))
            for name in archive.namelist()
            if name.startswith('xl/worksheets/sheet') and name.endswith('.xml')
        )
        metadata['app_properties_xml'] = archive.read('docProps/app.xml').decode('utf-8')
    return metadata


def normalized_row_hashes(frame, columns, numeric_columns):
    data = frame[columns].copy()
    for column in columns:
        if column == 'Date':
            data[column] = pd.to_datetime(data[column]).map(lambda value: 'd:' + value.isoformat())
        elif column in numeric_columns:
            data[column] = data[column].map(
                lambda value: 'null' if pd.isna(value) else 'n:' + float(value).hex()
            )
        else:
            data[column] = data[column].map(lambda value: 'null' if pd.isna(value) else 's:' + str(value))
    return [
        hashlib.sha256(json.dumps(list(row), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        for row in data.itertuples(index=False, name=None)
    ]


def original_column_checks(raw, aligned):
    rows = []
    numeric = raw.select_dtypes(include='number').columns.tolist()
    for column in raw.columns:
        left, right = raw[column], aligned[column]
        if column == 'Date':
            same = pd.to_datetime(left).eq(pd.to_datetime(right))
            close = same
            difference = np.nan
        elif column in numeric:
            a, b = left.to_numpy(dtype=float), right.to_numpy(dtype=float)
            same = (a == b) | (np.isnan(a) & np.isnan(b))
            close = np.isclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)
            difference = float(np.nanmax(np.abs(a - b)))
        else:
            same = left.fillna('<missing>').eq(right.fillna('<missing>'))
            close, difference = same, np.nan
        rows.append({
            'column': column, 'excel_missing': int(left.isna().sum()),
            'csv_missing': int(right.isna().sum()), 'exact_unequal': int(np.count_nonzero(~same)),
            'unequal_at_1e12_tolerance': int(np.count_nonzero(~close)), 'max_abs_difference': difference,
        })
    return pd.DataFrame(rows), numeric


def numeric_summary(data):
    rows = []
    for column in data.select_dtypes(include='number').columns:
        values = data[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        quantiles = np.quantile(finite, [0, .01, .05, .25, .5, .75, .95, .99, 1])
        rows.append({
            'column': column, 'n_records': len(values), 'missing': int(np.isnan(values).sum()),
            'infinite': int(np.isinf(values).sum()), 'negative': int((values < 0).sum()),
            'zero': int((values == 0).sum()), 'mean': finite.mean(), 'std': finite.std(ddof=1),
            **dict(zip(['min', 'P01', 'P05', 'Q1', 'median', 'Q3', 'P95', 'P99', 'max'], quantiles)),
        })
    return pd.DataFrame(rows)


def station_weather_groups(data, calendar):
    stations = sorted(data.Site.unique())
    indexed = {site: data.loc[data.Site.eq(site)].set_index('Date') for site in stations}
    references, rows = [], []
    for site in stations:
        part = indexed[site]
        matches = []
        for reference in references:
            overlap = part.index.intersection(indexed[reference].index)
            same = np.array_equal(
                part.loc[overlap, DAY_WEATHER].to_numpy(),
                indexed[reference].loc[overlap, DAY_WEATHER].to_numpy(),
            )
            if len(overlap) and same:
                matches.append((reference, len(overlap)))
        if matches:
            reference, overlap = matches[0]
        else:
            references.append(site)
            reference, overlap = site, len(part)
        rows.append({
            'Site': site, 'n_records': len(part), 'n_dates': part.index.nunique(),
            'first_date': part.index.min(), 'last_date': part.index.max(),
            'missing_calendar_dates': len(calendar.difference(part.index)),
            'longitude': part.Lon.iloc[0], 'latitude': part.Lat.iloc[0],
            'longitude_unique': part.Lon.nunique(), 'latitude_unique': part.Lat.nunique(),
            'weather_sequence_group': references.index(reference) + 1,
            'weather_reference_station': reference, 'same_weather_overlap_dates': overlap,
            'all_11_weather_columns_equal_on_overlap': True,
        })
    return pd.DataFrame(rows)


def flag_records(data):
    masks = pd.DataFrame({
        'RH_outside_0_100': data.Day_RH.lt(0) | data.Day_RH.gt(100),
        'BLH_nonpositive': data.Day_BLH.le(0),
        'SSR_negative': data.Day_SSR.lt(0),
        'PM_nonpositive': data.CPM.le(0),
        'O3_nonpositive': data.CO3.le(0),
        'prior_O3_spike_to_verify': data.Site.eq('1335A') & data.Date.isin(
            pd.to_datetime(['2016-02-24', '2016-02-25'])
        ),
    })
    combined = pd.concat([
        data[['source_excel_row', 'Date', 'Site', 'get_season', 'custom_year',
              'CPM', 'CO3', 'Day_RH', 'Day_BLH', 'Day_T2m', 'Day_SSR']], masks
    ], axis=1)
    return masks, combined.loc[masks.any(axis=1)].copy()


def extreme_pollutant_context(data):
    indexed = data.set_index(['Site', 'Date'])
    rows = []
    for column in ['CPM', 'CO3']:
        chosen = data.nlargest(8, column).index
        if column == 'CO3':
            known = data.index[data.Site.eq('1335A') & data.Date.isin(
                pd.to_datetime(['2016-02-24', '2016-02-25'])
            )]
            chosen = chosen.union(known, sort=False)
        for index in chosen:
            record = data.loc[index]
            peers = data.loc[data.Date.eq(record.Date) & data.Site.ne(record.Site), column]
            previous = (record.Site, record.Date - pd.Timedelta(days=1))
            following = (record.Site, record.Date + pd.Timedelta(days=1))
            rows.append({
                'source_excel_row': record.source_excel_row, 'Date': record.Date, 'Site': record.Site,
                'variable': column, 'value': record[column],
                'previous_calendar_day': indexed.loc[previous, column] if previous in indexed.index else np.nan,
                'next_calendar_day': indexed.loc[following, column] if following in indexed.index else np.nan,
                'other_stations': len(peers), 'other_stations_min': peers.min(),
                'other_stations_median': peers.median(), 'other_stations_max': peers.max(),
                'selection': 'top_eight_or_prior_verification_point',
            })
    return pd.DataFrame(rows)


def daily_screening_table(data, calendar, masks):
    data = pd.concat([data, masks], axis=1)
    rows = []
    for date, part in data.groupby('Date', sort=True):
        weather = part.drop_duplicates(DAY_WEATHER)
        row = {
            'Date': date, 'n_records': len(part), 'n_sites': part.Site.nunique(),
            'station_coverage_fraction': part.Site.nunique() / 10,
            'get_season': part.get_season.iloc[0], 'custom_year': int(part.custom_year.iloc[0]),
            'weather_vectors_on_date': len(weather),
            'same_weather_repeated_rows': len(part) - len(weather),
            'source_excel_rows': ','.join(str(value) for value in part.source_excel_row),
        }
        for column in DATE_WEATHER:
            row.update({f'{column}_uniqueweather_{name}': value for name, value in [
                ('min', weather[column].min()), ('median', weather[column].median()), ('max', weather[column].max())
            ]})
        for column in ['CPM', 'CO3']:
            row.update({f'{column}_stations_{name}': value for name, value in [
                ('min', part[column].min()), ('Q1', part[column].quantile(.25)),
                ('median', part[column].median()), ('Q3', part[column].quantile(.75)),
                ('max', part[column].max()),
            ]})
        row.update({f'n_{column}': int(part[column].sum()) for column in masks.columns})
        rows.append(row)
    daily = pd.DataFrame(rows).set_index('Date').reindex(calendar).rename_axis('Date').reset_index()
    count_columns = [
        'n_records', 'n_sites', 'weather_vectors_on_date', 'same_weather_repeated_rows',
        *['n_' + column for column in masks.columns],
    ]
    daily[count_columns] = daily[count_columns].fillna(0).astype(int)
    daily['station_coverage_fraction'] = daily.n_sites / 10
    daily['all_stations_absent'] = daily.n_sites.eq(0)
    return daily


def run(excel, csv, out):
    excel_hash, csv_hash = digest(excel), digest(csv)
    cluster_meta = json.loads(CLUSTER_META.read_text(encoding='utf-8'))
    model_meta = json.loads(MODEL_META.read_text(encoding='utf-8'))
    if excel_hash != cluster_meta['source_sha256'] or csv_hash != model_meta['source_sha256']:
        raise ValueError('Input SHA256 differs from the previous validated analysis')
    raw = pd.read_excel(excel)
    data = pd.read_csv(csv, parse_dates=['Date'], float_precision='round_trip')
    if len(raw) != len(data) or not data.source_excel_row.is_unique:
        raise ValueError('Excel-to-CSV source rows cannot be matched uniquely')
    data = data.sort_values('source_excel_row', kind='stable').reset_index(drop=True)
    if not np.array_equal(data.source_excel_row, np.arange(2, len(raw) + 2)):
        raise ValueError('Excel source row numbering is incomplete')
    checks, numeric = original_column_checks(raw, data)
    if checks.unequal_at_1e12_tolerance.sum():
        raise ValueError('Original worksheet values differ from the labeled records')
    source_hashes = normalized_row_hashes(raw, raw.columns, numeric)
    copied_hashes = normalized_row_hashes(data, raw.columns, numeric)
    row_unequal = np.asarray(source_hashes) != np.asarray(copied_hashes)
    provenance_mismatch = data.loc[row_unequal, ['source_excel_row', 'Date', 'Site']].copy()
    provenance_mismatch['excel_row_sha256'] = np.asarray(source_hashes)[row_unequal]
    provenance_mismatch['csv_row_sha256'] = np.asarray(copied_hashes)[row_unequal]
    if data.duplicated(['Site', 'Date']).any():
        raise ValueError('Duplicated station-date keys require investigation')
    if data.groupby('Date').get_season.nunique().gt(1).any():
        raise ValueError('Conflicting seasons on the same date')
    calendar_season = data.Date.dt.month.map({
        3: '春季', 4: '春季', 5: '春季', 6: '夏季', 7: '夏季', 8: '夏季',
        9: '秋季', 10: '秋季', 11: '秋季', 12: '冬季', 1: '冬季', 2: '冬季',
    })
    date_checks = {
        'season_calendar_mismatches': int(data.get_season.ne(calendar_season).sum()),
        'research_year_mismatches': int(data.custom_year.ne(
            data.Date.dt.year - data.Date.dt.month.le(2)
        ).sum()),
        'day_of_year_mismatches': int(data.DOY.ne(data.Date.dt.dayofyear).sum()),
        'month_mismatches': int(data.Month.ne(data.Date.dt.month).sum()),
        'nonmidnight_Date_records': int(data.Date.ne(data.Date.dt.normalize()).sum()),
        'Unix_time_vs_Python_ordinal_mismatches': int(data.Unix_time.ne(
            data.Date.map(lambda value: value.date().toordinal())
        ).sum()),
        'Unix_time_interpretation': 'The numeric values equal Python date.toordinal exactly. '
                                    'Use Date for chronology. Calendar timezone remains unspecified.',
    }
    np.testing.assert_allclose(data.Wind_speed, np.hypot(data.Day_U10, data.Day_V10), atol=1e-12, rtol=1e-12)
    calendar = pd.date_range(data.Date.min(), data.Date.max())
    coverage = station_weather_groups(data, calendar)
    masks, flags = flag_records(data)
    daily = daily_screening_table(data, calendar, masks)
    seasonal = data.groupby(['custom_year', 'get_season', 'Site'], sort=True).agg(
        n_records=('Date', 'size'), n_dates=('Date', 'nunique'),
        first_date=('Date', 'min'), last_date=('Date', 'max')
    ).reset_index()
    workbook = workbook_metadata(excel)
    distribution = numeric_summary(raw)
    tables = {
        '原始字段逐列核对.csv': checks,
        '行哈希不一致记录.csv': provenance_mismatch,
        '原始数值分布与缺失.csv': distribution,
        '站点覆盖与共享气象序列.csv': coverage,
        '逐日覆盖与个例筛查统计.csv': daily,
        '研究年季节站点覆盖.csv': seasonal,
        '需核查的原始站点记录.csv': flags,
        '污染物极值与相邻同日对照.csv': extreme_pollutant_context(data),
    }
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in tables.items():
        write_csv(table, out / filename)
    duplicate_rows = int(daily.same_weather_repeated_rows.sum())
    metadata = {
        'excel': str(excel.resolve()), 'excel_sha256': excel_hash,
        'labeled_csv': str(csv.resolve()), 'labeled_csv_sha256': csv_hash,
        'reference_cluster_metadata': str(CLUSTER_META), 'reference_model_metadata': str(MODEL_META),
        'records': len(data), 'sites': data.Site.nunique(), 'observed_dates': data.Date.nunique(),
        'first_date': data.Date.min().date().isoformat(), 'last_date': data.Date.max().date().isoformat(),
        'calendar_days': len(calendar), 'all_stations_absent_dates': int(daily.all_stations_absent.sum()),
        'full_10_station_dates': int(daily.n_sites.eq(10).sum()),
        'dates_with_partial_station_coverage': int(daily.n_sites.between(1, 9).sum()),
        'station_dates_missing_over_calendar': len(calendar) * data.Site.nunique() - len(data),
        'duplicated_station_dates': int(data.duplicated(['Site', 'Date']).sum()),
        'date_checks': date_checks,
        'missing_by_original_column': raw.isna().sum().to_dict(),
        'excel_original_fields': raw.columns.tolist(),
        'numeric_exact_mismatches': int(checks.exact_unequal.sum()),
        'tolerance_mismatches': int(checks.unequal_at_1e12_tolerance.sum()),
        'row_hash_method': 'SHA256 of JSON original-column order. Numeric values use float.hex, '
                           'dates ISO8601 and strings their original values. Source row numbers 2..35647.',
        'row_hash_mismatches': int(row_unequal.sum()),
        'excel_normalized_rows_sha256': hashlib.sha256(''.join(source_hashes).encode()).hexdigest(),
        'csv_normalized_rows_sha256': hashlib.sha256(''.join(copied_hashes).encode()).hexdigest(),
        'flag_counts': {name: int(mask.sum()) for name, mask in masks.items()},
        'flag_dates': {name: sorted(data.loc[mask, 'Date'].dt.strftime('%Y-%m-%d').unique().tolist())
                       for name, mask in masks.items()},
        'weather_columns_compared': DAY_WEATHER,
        'weather_sequence_groups': coverage.groupby('weather_sequence_group').Site.apply(list).to_dict(),
        'same_date_duplicate_weather_rows': duplicate_rows,
        'same_date_duplicate_weather_fraction': duplicate_rows / len(data),
        'date_weather_vector_counts': daily.loc[daily.n_records.gt(0), 'weather_vectors_on_date'].value_counts().to_dict(),
        'calendar_gap_dates': daily.loc[daily.all_stations_absent, 'Date'].dt.strftime('%Y-%m-%d').tolist(),
        'workbook': workbook,
        'units_and_aggregation': {
            'confirmed_from_workbook': [],
            'workbook_evidence': 'One data sheet, plain column headers, General header formats, '
                                 'no comments, custom properties, defined names or external links supplying definitions.',
            'filename_MDA8': 'A filename hint without a field-specific definition of CO3.',
            'Day_T2m': 'The original numeric range resembles Celsius. The workbook supplies no conversion protocol.',
            'Day_SSR': 'The original numbers are retained. Energy or flux units and accumulation '
                       'or averaging window are unspecified.',
            'CPM_CO3': 'Measurement units and averaging windows remain unverified.',
            'Day_prefix': 'Local/UTC day, hourly selection and aggregation method remain unverified.',
            'existing_code': 'The model design_matrix copies these Day_* fields as supplied and '
                             'does not establish their acquisition units or aggregation.',
        },
        'episode_aggregation': {
            'original_records': 'Retain every original station-day and source_excel_row.',
            'daily_weather': 'For screening summaries only, count distinct same-date 11-field '
                             'meteorological vectors once and report their min/median/max and vector count. '
                             'These vectors are repeated weather inputs, not verified ERA5 grid coordinates.',
            'daily_pollutants': 'Report all available stations using median, quartiles, min/max and site coverage. '
                                'Retain the station values for every candidate date.',
            'source_flags': 'Flag dates with RH outside 0..100 and the two existing ozone spikes for source '
                            'verification before ranking extreme episodes. Values are retained in this audit.',
            'relative_ranking': 'Seasonal relative quantiles can rank candidates while units and day definitions '
                                'are pending. Report support from both weather vectors and multiple stations.',
            'continuity': 'Check full-calendar gaps and adjacent dates for a candidate interval. Date summaries '
                          'show missing dates explicitly and do not impute observations.',
        },
        'output_sha256': {filename: digest(out / filename) for filename in tables},
        'code_sha256': digest(Path(__file__)),
    }
    (out / '个例输入质控.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )
    print('EPISODE_INPUT_QC_COMPLETE', {
        'records': len(data), 'row_hash_mismatches': int(row_unequal.sum()),
        'flag_counts': metadata['flag_counts'], 'weather_sequence_groups': metadata['weather_sequence_groups'],
        'missing_dates': metadata['all_stations_absent_dates'], 'outputs': str(out),
    }, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--excel', type=Path, default=EXCEL)
    parser.add_argument('--csv', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.excel, args.csv, args.out)
