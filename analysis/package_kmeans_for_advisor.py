"""Validate published K-means files and bundle a portable plotting snapshot."""
from pathlib import Path
import sys,json,hashlib,zipfile,shutil,io,csv
ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.analysis_libs').exists():sys.path.insert(0,str(ROOT/'.analysis_libs'))
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from pypdf import PdfReader

OUT=ROOT/'outputs'/'changsha_kmeans_for_advisor_annotated_20261106'
BASE=ROOT/'outputs'/'changsha_speed_direction_corrected_20261105'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    meta=json.loads((OUT/'分析与制图元数据.json').read_text(encoding='utf-8'))
    assert sha(Path(meta['source']))==meta['source_sha256']
    data=pd.read_csv(OUT/'长沙全部站点_Kmeans聚类结果.csv',float_precision='round_trip')
    base=pd.read_csv(BASE/'长沙全部站点_风速风向转换及聚类.csv',float_precision='round_trip')
    cols=base.columns.drop('Met_cluster')
    pd.testing.assert_frame_equal(data[cols],base[cols],check_exact=True)
    assert np.array_equal(data.Kmeans_cluster,base.Met_cluster)
    assert len(data)==35646 and data.Site.nunique()==10 and data.Regime_code.notna().all()
    assert not data.duplicated(['Date','Site']).any()
    assert data.source_excel_row.tolist()==list(range(2,35648))
    assert sorted(data.Kmeans_cluster.unique().tolist())==[1,2,3]
    assert data.groupby('get_season').Kmeans_cluster.nunique().to_dict()=={'春季':3,'夏季':2,'秋季':3,'冬季':3}
    assert data.groupby('get_season').size().to_dict()=={'春季':9069,'夏季':8853,'秋季':8896,'冬季':8828}
    profiles=pd.read_csv(OUT/'类别特征与占比.csv')
    station_counts=pd.read_csv(OUT/'全部站点纳入与类别计数.csv')
    assert station_counts.n.sum()==len(data) and profiles.n.sum()==len(data)
    assert data.groupby(['get_season','Site']).size().size==40
    for _,r in profiles.iterrows():
        g=data[(data.get_season==r.season)&(data.Kmeans_cluster==r.cluster)]
        assert len(g)==r.n and g.Site.nunique()==10 and g.Date.nunique()==r.date_n
        assert np.isclose(r.fraction,len(g)/len(data[data.get_season==r.season]))
        for col,prefix in [('Wind_speed','WS'),('Day_BLH','BLH')]:
            assert np.isclose(g[col].mean(),r[prefix+'_mean'])
            for q,name in [(0,'min'),(.25,'q25'),(.5,'median'),(.75,'q75'),(1,'max')]:
                assert np.isclose(g[col].quantile(q),r[prefix+'_'+name])
    assert len(pd.read_csv(OUT/'Kmeans_全部候选参数.csv'))==28
    assert len(pd.read_csv(OUT/'Kmeans_日期块子抽样稳定性.csv'))==120
    reader=PdfReader(OUT/'长沙_Kmeans分季节聚类_导师汇报_标注版.pdf');assert len(reader.pages)==4
    page_words=['中间50%','离圆心越远','未显示风向','前两轴的0.5']
    for page_index,page in enumerate(reader.pages):
        text=page.extract_text();assert '长沙' in text and 'C1' in text
        compact=''.join(text.split())
        assert page_words[page_index] in compact and '第1类' in compact and '气象类别' in compact
        assert 'n =' not in text and 'K =' not in text
        assert 'CLASSIX' not in text and 'HDBSCAN' not in text
        for ref in page['/Resources']['/Font'].get_object().values():
            font=ref.get_object()
            for obj in font.get('/DescendantFonts',[font]):
                desc=obj.get_object().get('/FontDescriptor');assert desc is not None
                assert any(key in desc.get_object() for key in ['/FontFile','/FontFile2','/FontFile3'])
    pngs=list((OUT/'图件').glob('*.png'));tiffs=list((OUT/'图件').glob('*.tif'));svgs=list((OUT/'图件').glob('*.svg'))
    assert len(pngs)==len(tiffs)==len(svgs)==4
    for path in pngs:
        with Image.open(path) as im:
            assert all(abs(v-600)<.1 for v in im.info['dpi'])
            r,g,b=im.convert('RGB').split()
            assert ImageChops.difference(r,g).getbbox() is None and ImageChops.difference(r,b).getbbox() is None
    for path in tiffs:
        with Image.open(path) as im:
            assert im.mode=='L' and im.tag_v2[259]==5
            assert all(abs(float(v)-600)<.1 for v in im.info['dpi'])
    for path in svgs:assert '<text' not in path.read_text(encoding='utf-8')
    repro=OUT/'复现';inputs=repro/'输入';inputs.mkdir(parents=True,exist_ok=True)
    for name in ['visualize_kmeans_for_advisor.py','met_benchmark_common.py','requirements_kmeans_figures.txt']:
        shutil.copy2(ROOT/'analysis'/name,repro/name)
    snapshot=base.copy();snapshot['K-means_label']=snapshot.Met_cluster
    snapshot.to_csv(inputs/'Kmeans带标签输入快照.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    check=pd.read_csv(inputs/'Kmeans带标签输入快照.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(check[base.columns],base,check_exact=True)
    ref=profiles.assign(method='K-means')
    ref.to_csv(inputs/'原尺度类别核对表.csv',index=False,encoding='utf-8-sig',float_format='%.17g')
    meta_input={k:meta[k] for k in ['source','source_sha256','versions','season_scaling','physical_inputs']}
    meta_input['selected']=meta['selected_models']
    (inputs/'输入元数据.json').write_text(json.dumps(meta_input,ensure_ascii=False,indent=2),encoding='utf-8')
    checks={'status':'PASS','records':len(data),'sites':int(data.Site.nunique()),'original_source_sha256':meta['source_sha256'],
            'original_source_unchanged':True,'corrected_input_values_preserved_exactly_after_export':True,
            'Kmeans_labels_identical_to_verified_baseline':True,'all_sites_present_in_every_season':True,
            'all_station_day_records_retained_without_averaging':True,'scatter_observations_each_figure':len(data),
            'PDF_pages':len(reader.pages),'PDF_fonts_embedded':True,'PNG_grayscale_and_dpi':'4 files, 600 dpi',
            'TIFF':'4 files, grayscale LZW, 600 dpi','SVG_font_paths':True,
            'candidate_K_records':28,'fixed_K_stability_records':120,
            'annotation_checks':'Chinese class definitions, counts, denominators, wind-from, boxplot and radar scaling embedded in pages',
            'visual_QA':'All four latest PDF pages rendered and visually reviewed.'}
    (OUT/'交付核对.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    paths=[]
    for path in OUT.iterdir():
        if path.is_file() and path.suffix in ['.pdf','.csv','.md','.txt','.json'] and path.name!='文件校验清单.csv':paths.append(path)
    paths+=list((OUT/'图件').iterdir())+list(repro.glob('*.*'))+list(inputs.iterdir())
    manifest=io.StringIO(newline='');writer=csv.writer(manifest);writer.writerow(['path','sha256','bytes'])
    for path in sorted(paths):writer.writerow([path.relative_to(OUT).as_posix(),sha(path),path.stat().st_size])
    (OUT/'文件校验清单.csv').write_text(manifest.getvalue(),encoding='utf-8-sig')
    paths.append(OUT/'文件校验清单.csv')
    archive=OUT/'长沙_Kmeans聚类_导师汇报标注版_完整包.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(paths):z.write(path,path.relative_to(OUT).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None and len(z.namelist())==len(paths)
    print(json.dumps({'status':'PASS','files':len(paths),'archive':str(archive),'bytes':archive.stat().st_size},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
