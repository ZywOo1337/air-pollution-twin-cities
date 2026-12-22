"""Reproduce station metadata from published research and official website assets."""
from pathlib import Path
import csv
import hashlib
import json
import re
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/beijing/raw/metadata'
OUT = ROOT / 'data/beijing/interim/metadata'
OFFICIAL = 'https://zx.bjmemc.com.cn/js/public_controller.js'
CAMBRIDGE = 'https://api.repository.cam.ac.uk/server/api/core/bitstreams/9ac73842-142f-4351-8fe4-244f87a8a5a9/content'


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    text = (RAW/'beijing_official_public_controller.js').read_text(encoding='utf-8')
    names_versions = [json.loads(m.group(1))['Table'] for m in re.finditer(
        r"(?:var\s+)?stationList\s*=\s*'(.*?)';", text)]
    coordinate_versions = [json.loads(m.group(1)) for m in re.finditer(
        r"(?:var\s+)?j_v2\s*=\s*'(.*?)';", text)]
    probes = json.loads((ROOT/'data/beijing/interim/pollution/probe_station_headers.json').read_text(encoding='utf-8'))
    target_names = set(probes[-1]['station_names'])
    selected_names = [(i, rows) for i, rows in enumerate(names_versions)
                      if {row.get('StationName') for row in rows} == target_names]
    assert len(selected_names) == 1
    name_version, name_rows = selected_names[0]
    station_numbers = {row['StationNumber'] for row in name_rows}
    eligible = [(i, rows) for i, rows in enumerate(coordinate_versions)
                if {row['zname'] for row in rows} == station_numbers]
    # The final legacy-ID profile is the official corrected version, preceding
    # the current site's remapped station numbers. Preserve every alternative.
    coordinate_version, coordinate_rows = eligible[-1]
    coords = {row['zname']:row['list'][0] for row in coordinate_rows}
    alt = {row['zname']:row['list'][0] for row in eligible[0][1]}
    with (RAW/'BJ_sites_meta_2016_Cambridge.csv').open(encoding='utf-8-sig',newline='') as f:
        old = list(csv.DictReader(f))
    rows = []
    for row in old:
        rows.append(dict(station_name=row['Name'], Site='BJ_legacy_'+row['Acronym'],
            network_epoch='legacy_35', Lon=float(row['Longitude']), Lat=float(row['Latitude']),
            station_type=row['Type'], official_station_number='',
            coordinate_source=CAMBRIDGE, coordinate_profile='Cambridge_2016_station_metadata',
            alternate_Lon='',alternate_Lat='', alternate_025_grid_changes=False,
            station_full_name=row['Full_name']))
    for row in name_rows:
        name, number = row['StationName'], row['StationNumber']
        p, a = coords[number], alt[number]
        lon, lat = float(p['heng'].rstrip(',')), float(p['shu'].rstrip(','))
        alon, alat = float(a['heng'].rstrip(',')), float(a['shu'].rstrip(','))
        grid = lambda x: round(x*4)/4
        kind = ('Clean control site' if '对照' in name else
                'Regional background site' if '区域' in name else
                'Monitoring site')
        rows.append(dict(station_name=name,Site='BJ_2021_'+number,
            network_epoch='revised_2021_35', Lon=lon,Lat=lat,station_type=kind,
            official_station_number=number,coordinate_source=OFFICIAL,
            coordinate_profile=f'official_historical_names_{name_version}_coords_{coordinate_version}',
            alternate_Lon=alon,alternate_Lat=alat,
            alternate_025_grid_changes=(grid(lon),grid(lat))!=(grid(alon),grid(alat)),
            station_full_name=name))
    assert len(rows)==70 and len({r['station_name'] for r in rows})==70
    for row in rows:
        assert 115 < row['Lon'] < 118 and 39 < row['Lat'] < 42
        row['nearest_grid_Lon'] = round(row['Lon']*4)/4
        row['nearest_grid_Lat'] = round(row['Lat']*4)/4
    path=OUT/'beijing_station_metadata.csv'
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    provenance = {'generated_utc':datetime.now(timezone.utc).isoformat(),
        'n_rows':len(rows),'n_unique_nearest_025_grids':len({(r['nearest_grid_Lon'],r['nearest_grid_Lat']) for r in rows}),
        'legacy_source_doi':'https://doi.org/10.17863/CAM.85111',
        'official_asset_url':OFFICIAL,'selected_station_name_profile_index':name_version,
        'selected_coordinate_profile_index':coordinate_version,
        'selection':'Exact 35-name match to the raw 2025-02-28 observation header; corrected legacy-ID coordinates retained in the official controller asset.',
        'no_geocoding':True,'cross_epoch_merge':False,
        'alternative_coordinate_grid_change_sites':[r['station_name'] for r in rows if r['alternate_025_grid_changes']],
        'sources':[{'file':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in [RAW/'beijing_official_public_controller.js',RAW/'BJ_sites_meta_2016_Cambridge.csv']],
        'all_station_name_profiles':names_versions,'all_coordinate_profiles':coordinate_versions}
    (OUT/'station_metadata_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Metadata rows:',len(rows),'unique nearest ERA5 grids:',provenance['n_unique_nearest_025_grids'])
    print('Alternate coordinates change grid:',len(provenance['alternative_coordinate_grid_change_sites']))


if __name__=='__main__':
    build()
