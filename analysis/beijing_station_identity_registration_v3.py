"""Register a source-verified, limited station-identity sensitivity; never fit.

Only equal coordinates AND the same official historical station number permit
a merge. This does not equate every old/new 35-station network member.
"""
from pathlib import Path
import sys,json,hashlib,csv,urllib.request,argparse
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
import pandas as pd
import numpy as np

OUT=ROOT/'outputs/beijing_optimization_20261117/station_identity_sensitivity'
SOURCE=ROOT/'outputs/beijing_preprocessing_20261116/北京逐站逐日_污染与气象_全量.parquet'
META=ROOT/'data/beijing/interim/metadata/beijing_station_metadata.csv'
PROVENANCE=META.parent/'station_metadata_provenance.json'
OFFICIAL=ROOT/'data/beijing/raw/metadata/beijing_official_public_controller.js'
CAMBRIDGE=OFFICIAL.parent/'BJ_sites_meta_2016_Cambridge.csv'
EXPECTED_IDS={'6','7','9','10','11','13','15','18','20','21','24','25','26','27','28','32','38'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()

def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def build_evidence():
    provenance=json.loads(PROVENANCE.read_text(encoding='utf-8'))
    oldnames={r['StationNumber']:next(v for k,v in r.items() if k.startswith('StationName'))
              for r in provenance['all_station_name_profiles'][0]}
    newnames={r['StationNumber']:r['StationName'] for r in provenance['all_station_name_profiles'][5]}
    def coordinates(p):
        return {r['zname']:(float(r['list'][0]['heng'].rstrip(',')),float(r['list'][0]['shu'].rstrip(','))) for r in p}
    first_coords=coordinates(provenance['all_coordinate_profiles'][0])
    corrected_coords=coordinates(provenance['all_coordinate_profiles'][5])
    stations=pd.read_csv(META,keep_default_na=False,dtype={'official_station_number':str})
    old=stations.loc[stations.network_epoch.eq('legacy_35')]
    revised=stations.loc[stations.network_epoch.eq('revised_2021_35')]
    assert len(old)==len(revised)==35
    rows=[]
    for r in old.itertuples():
        pos=(float(r.Lon),float(r.Lat))
        ids=[i for i,c in first_coords.items() if c==pos]
        bridge='Cambridge coordinate exactly equals official old-profile coordinate'
        if not ids:
            aliases=[r.station_name,*r.station_full_name.split('，')]
            ids=list({s['StationNumber'] for profile in provenance['all_station_name_profiles'][:4]
                      for s in profile if s.get('StationName') in aliases})
            bridge='Exact source full-name alias in official old profiles (no approximate/geographic match)'
        assert len(ids)==1,(r.Site,ids)
        number=ids[0]
        new=revised.loc[revised.official_station_number.eq(number)]
        if len(new):
            assert len(new)==1
            n=new.iloc[0]
            assert n.station_name==newnames[number]
            assert (float(n.Lon),float(n.Lat))==corrected_coords[number]
            equal=pos==corrected_coords[number]
            rows.append(dict(official_historical_number=number,old_Site=r.Site,
                old_station_name=r.station_name,new_Site=n.Site,new_station_name=n.station_name,
                old_Lon=pos[0],old_Lat=pos[1],new_Lon=float(n.Lon),new_Lat=float(n.Lat),
                official_old_Lon=first_coords[number][0],official_old_Lat=first_coords[number][1],
                official_old_name=oldnames[number],official_new_name=newnames[number],
                bridge_to_official_number=bridge,coordinates_exactly_equal=equal,
                merge_permitted=equal,canonical_Site='BJ_verified_'+number if equal else '',
                official_old_names_profile=0,official_new_names_profile=5,
                official_old_coordinates_profile=0,official_new_coordinates_profile=5))
    evidence=pd.DataFrame(rows)
    verified=evidence.loc[evidence.merge_permitted].copy()
    assert len(evidence)==21 and len(verified)==17
    assert set(verified.official_historical_number)==EXPECTED_IDS
    mapping={s:s for s in stations.Site}
    for r in verified.itertuples():
        mapping[r.old_Site]=r.canonical_Site;mapping[r.new_Site]=r.canonical_Site
    assert len(mapping)==70 and len(set(mapping.values()))==53
    table=stations[['Site','station_name','network_epoch','Lon','Lat','official_station_number']].copy()
    table['canonical_Site']=table.Site.map(mapping)
    table['merged_with_source_verified_identity']=table.Site.ne(table.canonical_Site)
    table['original_feature']='site_'+table.Site
    table['canonical_feature']='site_'+table.canonical_Site
    return stations,evidence,verified,table

def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'identity_protocol.json').exists(),'Identity registration is immutable; do not overwrite.'
    # Fetch bytes without replacing the archived primary source.
    live=urllib.request.urlopen('https://zx.bjmemc.com.cn/js/public_controller.js',timeout=30).read()
    assert hashlib.sha256(live).hexdigest()==sha(OFFICIAL),'Official archived asset changed; inspect before registration.'
    stations,evidence,verified,mapping=build_evidence()
    cols=['Date','Site','station_name','network_epoch','custom_year','CPM','CO3']
    data=pd.read_parquet(SOURCE,columns=cols).sort_values(['Date','Site'],kind='stable').reset_index(drop=True)
    data.Date=pd.to_datetime(data.Date).dt.as_unit('ns')
    data.insert(0,'source_row',np.arange(len(data),dtype=np.int64))
    assert len(data)==127225 and not data.duplicated(['Date','Site']).any()
    mapper=dict(zip(mapping.Site,mapping.canonical_Site))
    data['canonical_Site']=data.Site.map(mapper)
    assert data.canonical_Site.notna().all() and data.canonical_Site.nunique()==53
    data['identity_merged']=data.Site.ne(data.canonical_Site)
    mapping.to_csv(OUT/'station_identity_70_to53.csv',index=False,encoding='utf-8-sig')
    evidence.to_csv(OUT/'official_identity_evidence_all21_common_numbers.csv',index=False,encoding='utf-8-sig')
    verified.to_csv(OUT/'official_identity_evidence_17_pairs.csv',index=False,encoding='utf-8-sig')
    data.to_parquet(OUT/'all70_source_row_canonical.parquet',index=False)
    unseen=[];counts=[]
    for target in ['CPM','CO3']:
        for year in range(2018,2025):
            start=pd.Timestamp(year,3,1);stop=pd.Timestamp(year+1,3,1)
            valid=data[target].notna();tr=valid&data.Date.lt(start);te=valid&data.Date.ge(start)&data.Date.lt(stop)
            old_seen=set(data.loc[tr,'Site']);canonical_seen=set(data.loc[tr,'canonical_Site'])
            original_unseen=te&~data.Site.isin(old_seen)
            canonical_unseen=te&~data.canonical_Site.isin(canonical_seen)
            counts.append(dict(target=target,outer_year=year,n_test=int(te.sum()),
                original_train_identities=len(old_seen),canonical_train_identities=len(canonical_seen),
                original_unseen_test_records=int(original_unseen.sum()),canonical_unseen_test_records=int(canonical_unseen.sum()),
                source_verified_inheritance_records=int((original_unseen&~canonical_unseen).sum())))
            q=data.loc[original_unseen].copy();q['target']=target;q['outer_year']=year
            q['canonical_identity_seen_in_training']=q.canonical_Site.isin(canonical_seen)
            unseen.append(q)
    unseen=pd.concat(unseen,ignore_index=True)
    assert len(unseen)==2490 and set(unseen.outer_year)=={2020}
    assert unseen.groupby('target').size().to_dict()=={'CPM':1245,'CO3':1245}
    unseen.to_parquet(OUT/'forward_unseen_original70_keys.parquet',index=False)
    pd.DataFrame(counts).to_csv(OUT/'forward_identity_seen_counts.csv',index=False,encoding='utf-8-sig')
    files=['station_identity_70_to53.csv','official_identity_evidence_all21_common_numbers.csv',
           'official_identity_evidence_17_pairs.csv','all70_source_row_canonical.parquet',
           'forward_unseen_original70_keys.parquet','forward_identity_seen_counts.csv']
    sources=[SOURCE,META,PROVENANCE,OFFICIAL,CAMBRIDGE,Path(__file__)]
    protocol=dict(status='source_identity_registered_before_new_fits',
        generated_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Finite matched-parameter 53-versus-original70 station-identity sensitivity; not a replacement of sealed main results.',
        permitted_merge_rule='Same official historical station number AND exact equality of the old and new source coordinates. No nearest-distance, fuzzy-name or column-order matching.',
        official_asset_url='https://zx.bjmemc.com.cn/js/public_controller.js',
        official_live_bytes_equal_archived=True,official_live_sha256=hashlib.sha256(live).hexdigest(),
        cambridge_metadata_doi='https://doi.org/10.17863/CAM.85111',
        archive_station_change_notice='https://quotsoft.net/air/',
        original_versions=70,canonical_identities=53,source_verified_pairs=17,
        common_official_numbers=21,unmerged_coordinate_version_difference_pairs=4,
        old_only_official_numbers=14,new_only_official_numbers=14,
        no_proof_of_physical_relocation_dates='Coordinate-version differences are not themselves proof of a physical move; all four remain separate.',
        canonical_definition='Both members of each verified pair map to BJ_verified_<historical official number>; all other 36 original Site strings are preserved individually.',
        retained_non_site_predictors=39,canonical_onehot_predictors=53,total_weather_predictors=92,
        canonical_feature_order=sorted('site_'+s for s in set(mapper.values())),
        feature_replacement='Replace every original site_* feature with the 53 canonical_feature_order columns. Preserve original39 non-site values, Date/Site/source_row and targets exactly.',
        implementation='mapped=data.Site.map(dict(zip(mapping.Site,mapping.canonical_Site))); pd.get_dummies(mapped,prefix="site",dtype=np.float32).reindex(columns=canonical_feature_order,fill_value=0)',
        fixed_model_comparison='PM and O3 weather shared39 uniform, researchyears2018-2024; reuse corresponding sealed original70 uniform choice, exact rounds, seed20261116, training/test keys, weights and CUDA backend; 14 true new fits, no re-selection.',
        results_preserved='Original70 forward/blocked/SHAP/global100 refits and threshold products are not edited. This is an additional encoding sensitivity only.',
        original2020_unseen_first_valid_date='2021-01-24',original2020_unseen_last_date='2021-02-28',
        original2020_unseen_valid_records_per_target=1245,
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        files_sha256={f:sha(OUT/f) for f in files},new_model_fits_at_registration=0)
    protocol['signature']=hashlib.sha256(json.dumps(protocol,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    save(OUT/'identity_protocol.json',protocol)
    print(json.dumps(dict(status=protocol['status'],signature=protocol['signature'],protocol_sha256=sha(OUT/'identity_protocol.json'),counts=counts),ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--freeze',action='store_true');a=ap.parse_args()
    if a.freeze:freeze()
