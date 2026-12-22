"""Validate preserved records and publication exports, then bundle deliverables."""
from pathlib import Path
import sys,json,hashlib,zipfile,io,csv
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from pypdf import PdfReader

OUT=ROOT/'outputs'/'changsha_clustering_benchmark_20261105'
BASE=ROOT/'outputs'/'changsha_speed_direction_corrected_20261105'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def main():
    meta=json.loads((OUT/'比较分析元数据.json').read_text(encoding='utf-8'))
    assert sha(Path(meta['source']))==meta['source_sha256']
    data=pd.read_csv(OUT/'长沙全部站点_三方法逐条结果.csv',float_precision='round_trip')
    baseline=pd.read_csv(BASE/'长沙全部站点_风速风向转换及聚类.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(data[baseline.columns],baseline,check_exact=True)
    raw=pd.read_excel(meta['source'])
    preserved=data[raw.columns].copy();preserved.Date=pd.to_datetime(preserved.Date)
    pd.testing.assert_frame_equal(raw,preserved,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    assert len(data)==35646 and data.Site.nunique()==10
    assert data.source_excel_row.tolist()==list(range(2,35648))
    assert not data.duplicated(['Date','Site']).any()
    np.testing.assert_allclose(data.Wind_speed,np.hypot(data.Day_U10,data.Day_V10),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(data.Wind_from_deg,np.degrees(np.arctan2(-data.Day_U10,-data.Day_V10))%360,rtol=1e-12,atol=1e-12)
    baseline_k=data.Met_cluster.astype(int)
    assert np.array_equal(baseline_k,data['K-means_label'])
    profiles=pd.read_csv(OUT/'原尺度类别中心与占比.csv')
    for row in meta['selected']:
        part=data[data.get_season==row['season']]
        lab=part[row['method']+'_label']
        assert lab.notna().all() and set(lab).issubset(set(range(1,9))|{-1})
        assert int((lab<0).sum())==row['noise_n']
        assert lab[lab>0].nunique()==row['K']
        assert np.isclose((lab>0).mean(),row['coverage'])
        p=profiles[(profiles.season==row['season'])&(profiles.method==row['method'])]
        assert int(p.n.sum())==len(part) and np.isclose(p.fraction.sum(),1)
        for _,r in p.iterrows():assert int(r.n)==int((lab==r.cluster).sum())
    candidates=pd.read_csv(OUT/'全部候选参数.csv')
    stability=pd.read_csv(OUT/'日期块子抽样稳定性.csv')
    order=pd.read_csv(OUT/'输入行顺序敏感性.csv')
    assert len(candidates)==364 and len(stability)==360 and len(order)==36
    assert candidates.groupby(['season','method']).size().to_dict()=={
        (s,m):n for s in data.get_season.unique() for m,n in [('K-means',7),('CLASSIX',48),('HDBSCAN',36)]}
    figures=[]
    for path in sorted((OUT/'图件').glob('*.pdf')):
        reader=PdfReader(path);assert len(reader.pages)==1
        fonts=reader.pages[0]['/Resources']['/Font'].get_object()
        for ref in fonts.values():
            font=ref.get_object()
            descendants=font.get('/DescendantFonts',[font])
            for item in descendants:
                f=item.get_object();descriptor=f.get('/FontDescriptor')
                assert descriptor is not None
                assert any(k in descriptor.get_object() for k in ['/FontFile','/FontFile2','/FontFile3'])
        figures.append({'file':path.name,'pages':1,'fonts_embedded':True})
    assert len(figures)==3
    for path in sorted((OUT/'图件').glob('*.png')):
        with Image.open(path) as im:
            assert all(abs(d-600)<.1 for d in im.info['dpi'])
            rgb=im.convert('RGB');r,g,b=rgb.split()
            assert ImageChops.difference(r,g).getbbox() is None
            assert ImageChops.difference(r,b).getbbox() is None
    tiffs=list((OUT/'图件').glob('*.tif'));assert len(tiffs)==1
    with Image.open(tiffs[0]) as im:
        assert im.mode=='L' and im.tag_v2[259]==5
        assert all(abs(float(d)-600)<.1 for d in im.info['dpi'])
    record={
        'source_sha256_verified':meta['source_sha256'],
        'original_workbook_fields_preserved_rtol':1e-12,
        'corrected_input_columns_preserved_exactly':True,
        'n_records':len(data),'n_stations':int(data.Site.nunique()),
        'all_methods_have_a_label_for_every_record_including_noise':True,
        'Kmeans_labels_match_corrected_baseline_exactly':True,
        'candidate_fits':len(candidates),'stability_refits':len(stability),'row_order_refits':len(order),
        'pdf_files':figures,'png_dpi':600,'png_grayscale_verified':True,
        'main_tiff':'600 dpi grayscale, LZW',
        'visual_QA':'All three final PDF pages rendered and visually reviewed.',
        'limitations':'Finite grids; fixed-parameter stability; station-day repetitions are weights, not independent weather observations.'}
    (OUT/'验证记录.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    files={}
    for path in OUT.glob('*.csv'):files['数据/'+path.name]=path
    for name in ['结果解释与方法.md','使用说明.md','验证记录.json','比较分析元数据.json']:
        files[name]=OUT/name
    for path in (OUT/'图件').iterdir():
        if path.suffix in ['.png','.pdf','.svg','.tif']:files['图件/'+path.name]=path
    for name in ['benchmark_met_clustering.py','plot_met_benchmark.py','met_benchmark_common.py','requirements_met_benchmark.txt','verify_package_met_benchmark.py']:
        files['复现/'+name]=ROOT/'analysis'/name
    for name in ['长沙全部站点_风速风向转换及聚类.csv','修正版分析元数据.json']:
        files['复现/输入/'+name]=BASE/name
    manifest=io.StringIO(newline='');writer=csv.writer(manifest);writer.writerow(['archive_path','sha256','bytes'])
    for arc,path in sorted(files.items()):writer.writerow([arc,sha(path),path.stat().st_size])
    (OUT/'文件校验清单.csv').write_text(manifest.getvalue(),encoding='utf-8-sig')
    files['文件校验清单.csv']=OUT/'文件校验清单.csv'
    archive=OUT/'长沙_三种聚类方法对比_完整结果.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for arc,path in sorted(files.items()):z.write(path,arc)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
    print(json.dumps({'validation':'PASS','archive':str(archive),'file_count':len(files),'bytes':archive.stat().st_size},ensure_ascii=False))

if __name__=='__main__':main()
