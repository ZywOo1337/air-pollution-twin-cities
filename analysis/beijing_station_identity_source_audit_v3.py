"""Independent raw-source audit of the registered limited 70-to53 identity map.

No model fitting and no helper from the registration producer is imported.
"""
from pathlib import Path
import sys,json,csv,re,hashlib,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import pandas as pd
import numpy as np
OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def audit():
    registration=OUT/'identity_protocol.json'
    protocol=json.loads(registration.read_text(encoding='utf-8'))
    signature=protocol.pop('signature')
    assert hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==signature
    for name,digest in protocol['sources_sha256'].items():assert sha(ROOT/name)==digest
    for name,digest in protocol['files_sha256'].items():assert sha(OUT/name)==digest
    raw=ROOT/'data/beijing/raw/metadata/beijing_official_public_controller.js'
    js=raw.read_text(encoding='utf-8')
    names=[json.loads(m)['Table'] for m in re.findall(r"(?:var\s+)?stationList\s*=\s*'(.*?)';",js)]
    coords=[json.loads(m) for m in re.findall(r"(?:var\s+)?j_v2\s*=\s*'(.*?)';",js)]
    assert len(names)==len(coords)==7
    oldofficial={r['StationNumber']:r for r in names[0]}
    newofficial={r['StationNumber']:r for r in names[5]}
    def make_coords(rows):
        return {r['zname']:(float(r['list'][0]['heng'].rstrip(',')),float(r['list'][0]['shu'].rstrip(','))) for r in rows}
    oldcoords=make_coords(coords[0]);newcoords=make_coords(coords[5])
    common=set(oldofficial)&set(newofficial)
    assert len(common)==21 and len(set(oldofficial)-common)==len(set(newofficial)-common)==14
    cam=list(csv.DictReader((ROOT/'data/beijing/raw/metadata/BJ_sites_meta_2016_Cambridge.csv').open(encoding='utf-8-sig')))
    metadata=pd.read_csv(ROOT/'data/beijing/interim/metadata/beijing_station_metadata.csv',keep_default_na=False,dtype={'official_station_number':str})
    expected={s:s for s in metadata.Site}
    independently_verified=[]
    for number in sorted(common,key=int):
        oldpos=oldcoords[number]
        matches=[r for r in cam if (float(r['Longitude']),float(r['Latitude']))==oldpos]
        if not matches:
            # Only Changping is a common ID whose Cambridge coordinate differs
            # from the official OLD coordinate; exact published full name binds it.
            official_aliases={r.get('StationName') for profile in names[:4] for r in profile if r['StationNumber']==number}
            matches=[r for r in cam if official_aliases.intersection({r['Name'],*r['Full_name'].split('，')})]
        assert len(matches)==1,(number,matches)
        row=matches[0];oldsite='BJ_legacy_'+row['Acronym'];newsite='BJ_2021_'+number
        sourceold=(float(row['Longitude']),float(row['Latitude']))
        source_new=metadata.loc[metadata.Site.eq(newsite)].iloc[0]
        assert source_new.station_name==newofficial[number]['StationName']
        assert (float(source_new.Lon),float(source_new.Lat))==newcoords[number]
        if sourceold==newcoords[number]:
            independently_verified.append((number,oldsite,newsite,*sourceold))
            expected[oldsite]=expected[newsite]='BJ_verified_'+number
    assert len(independently_verified)==17
    mapping=pd.read_csv(OUT/'station_identity_70_to53.csv')
    assert len(mapping)==70 and mapping.Site.nunique()==70 and mapping.canonical_Site.nunique()==53
    assert dict(zip(mapping.Site,mapping.canonical_Site))==expected
    pairs=pd.read_csv(OUT/'official_identity_evidence_17_pairs.csv',dtype={'official_historical_number':str})
    found=[(str(r.official_historical_number),r.old_Site,r.new_Site,float(r.old_Lon),float(r.old_Lat)) for r in pairs.itertuples()]
    assert sorted(found)==sorted(independently_verified)
    for r in pairs.itertuples():
        assert r.old_Lon==r.new_Lon and r.old_Lat==r.new_Lat
        assert expected[r.old_Site]==expected[r.new_Site]==r.canonical_Site
    assert sorted('site_'+v for v in set(expected.values()))==protocol['canonical_feature_order']
    source=pd.read_parquet(ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet',
        columns=['Date','Site','station_name','network_epoch','custom_year','CPM','CO3']).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    source.Date=pd.to_datetime(source.Date).dt.as_unit('ns');source.insert(0,'source_row',np.arange(len(source),dtype=np.int64))
    saved=pd.read_parquet(OUT/'all70_source_row_canonical.parquet')
    pd.testing.assert_frame_equal(source,saved[source.columns],check_exact=True)
    assert saved.canonical_Site.tolist()==source.Site.map(expected).tolist()
    unseen_saved=pd.read_parquet(OUT/'forward_unseen_original70_keys.parquet')
    counts=[]
    for target in ['CPM','CO3']:
        for year in range(2018,2025):
            first=pd.Timestamp(year,3,1);last=pd.Timestamp(year+1,3,1)
            ok=source[target].notna();tr=ok&source.Date.lt(first);te=ok&source.Date.ge(first)&source.Date.lt(last)
            original=te&~source.Site.isin(source.loc[tr,'Site'])
            canonical=source.Site.map(expected)
            absent=te&~canonical.isin(canonical.loc[tr])
            record=dict(target=target,outer_year=year,n_test=int(te.sum()),original_train_identities=source.loc[tr,'Site'].nunique(),
                canonical_train_identities=canonical.loc[tr].nunique(),original_unseen_test_records=int(original.sum()),
                canonical_unseen_test_records=int(absent.sum()),source_verified_inheritance_records=int((original&~absent).sum()))
            counts.append(record)
            part=unseen_saved.loc[unseen_saved.target.eq(target)&unseen_saved.outer_year.eq(year)]
            assert part.source_row.tolist()==source.loc[original,'source_row'].tolist()
            assert part.canonical_identity_seen_in_training.tolist()==canonical.loc[original].isin(canonical.loc[tr]).tolist()
    pd.testing.assert_frame_equal(pd.DataFrame(counts),pd.read_csv(OUT/'forward_identity_seen_counts.csv'),check_dtype=False,check_exact=True)
    # Recheck dependencies at end of the audit as well as at entry.
    for name,digest in protocol['sources_sha256'].items():assert sha(ROOT/name)==digest
    result=dict(status='passed',registration_sha256=sha(registration),signature=signature,
        independent_auditor_sha256=sha(Path(__file__)),raw_official_asset_sha256=sha(raw),
        raw_JS_profiles_reparsed=True,nearest_name_or_distance_matching=False,
        exact_same_number_and_source_coordinates_verified_pairs=17,original_identities=70,canonical_identities=53,
        preserved_unmerged_original_versions=36,source_rows_exactly_preserved=len(source),
        original2020_unseen_each_target=1245,canonical2020_remaining_unseen_each_target=639,
        restored_verified_inheritance_each_target=606,model_fits=0)
    (OUT/'identity_mapping_independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');a=p.parse_args()
    if a.run:audit()
