from pathlib import Path
import json
import hashlib
import zipfile
import shutil
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'changsha_met_radar_01a1a94b_20261105'
meta=json.loads((OUT/'气象聚类元数据.json').read_text(encoding='utf-8'))
source=Path(meta['source'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
original=pd.read_excel(source)
data=pd.read_csv(OUT/'长沙全部站点_气象聚类逐条结果.csv',float_precision='round_trip')
assert len(data)==len(original)==35646 and data.Site.nunique()==10
assert data.source_excel_row.tolist()==list(range(2,35648))
assert not data.duplicated(['Site','Date']).any()
for col in original.columns:
    if col=='Date':assert data[col].tolist()==pd.to_datetime(original[col]).dt.strftime('%Y-%m-%d').tolist()
    elif pd.api.types.is_numeric_dtype(original[col]):assert np.array_equal(data[col].to_numpy(),original[col].to_numpy()),col
    else:assert data[col].tolist()==original[col].tolist(),col
assert np.array_equal(data.Wind_vector_magnitude.to_numpy(),np.hypot(data.Day_U10,data.Day_V10))
for p in meta['profiles']:
    g=data[(data.get_season==p['season'])&(data.Met_cluster_within_season==p['cluster'])]
    assert len(g)==p['n'] and g.Site.nunique()==10
    assert np.isclose(g.Day_BLH.mean(),p['mean_blh'],atol=1e-10)
    assert np.isclose(g.Wind_vector_magnitude.mean(),p['mean_wind_vector_magnitude'],atol=1e-12)
figures=OUT/'图件'
pngs=list(figures.rglob('*.png'))
pdfs=list(figures.rglob('*.pdf'))
assert len(pngs)==6 and len(pdfs)==6
for p in pngs:
    with Image.open(p) as im:
        assert all(abs(x-600)<.1 for x in im.info['dpi']),p.name
        r,g,b=im.convert('RGB').split()
        assert ImageChops.difference(r,g).getbbox() is None,p.name
        assert ImageChops.difference(r,b).getbbox() is None,p.name
for p in pdfs:
    reader=PdfReader(p)
    assert len(reader.pages)==1
    fonts=reader.pages[0]['/Resources']['/Font'].get_object()
    for key,ref in fonts.items():
        font=ref.get_object()
        descendants=font.get('/DescendantFonts',[])
        descs=[d.get_object().get('/FontDescriptor') for d in descendants]
        if not descs:descs=[font.get('/FontDescriptor')]
        assert all(d is not None and any(k in d.get_object() for k in ['/FontFile','/FontFile2','/FontFile3']) for d in descs),(p.name,key)
tiff=figures/'长沙_分季节气象聚类雷达图_黑白.tif'
with Image.open(tiff) as im:
    assert im.mode=='L' and im.size==(4440,4920)
    assert im.tag_v2[259]==5
    assert all(abs(float(x)-600)<.1 for x in im.info['dpi'])
code=OUT/'复现代码';code.mkdir(exist_ok=True)
shutil.copy2(ROOT/'analysis'/'met_radar.py',code/'met_radar.py')
shutil.copy2(ROOT/'analysis'/'requirements_o3.txt',code/'requirements.txt')
readme='''# 长沙气象聚类雷达图交付说明

主图为图件目录中的“长沙_分季节气象聚类雷达图_黑白”。PDF为嵌入字体的矢量文件，适合排版；PNG和灰度TIFF为600 dpi。另附英文合图及四个中文单季图，均含PDF、SVG和PNG。

所有10个站点、35,646条站点日记录均参与主分析，没有做站点平均或删除共享气象记录。主分析仅使用Day_U10、Day_V10、Day_BLH；风矢量模作为派生量仅用于展示。风向由U/V共同表达，没有将0—360度直接放入普通欧氏聚类。

请配合“方法与图注.md”阅读。雷达图使用全时段统一Z尺度，径向已平移，多边形面积没有综合扩散能力的物理含义。季节内类别独立编号；本次聚类不是PM2.5或O3浓度聚类。单条记录所属类别可通过source_excel_row、Site、Date追溯；原始全部字段保留在逐条结果CSV中。该CSV为UTF-8编码，可通过Excel“数据→从文本/CSV”导入。

## 复现

针对当前这份原始Excel，使用Python 3.12，安装复现代码中的requirements.txt。在Windows环境中可使用微软雅黑和Times New Roman；交付PDF已嵌入字体。

```powershell
python -m pip install -r .\\复现代码\\requirements.txt
python .\\复现代码\\met_radar.py --source "你的原始数据.xlsx" --out ".\\重新计算结果" --stage all --bootstrap 30
```

仅调整图形样式时，可在已有拟合结果上运行`--stage render`，无需重新拟合。脚本有原始数据记录数与字段检查；数据版本更新后应先核对检查条件。
'''
(OUT/'使用与复现说明.md').write_text(readme,encoding='utf-8')
checks={'source_unchanged':True,'all_original_fields_preserved':True,'record_n':len(data),'station_n':int(data.Site.nunique()),
        'each_cluster_contains_all_10_sites':True,'png_count':len(pngs),'pdf_count':len(pdfs),
        'all_png_monochrome_600dpi':True,'pdf_fonts_embedded':True,'tiff_grayscale_lzw_600dpi':True,
        'season_n':data.groupby('get_season').size().to_dict(),
        'season_K':{s['season']:s['K'] for s in meta['summaries']}}
(OUT/'交付核对.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
files=[]
for folder in ['图件','复现代码']:
    files.extend((p,p.relative_to(OUT)) for p in (OUT/folder).rglob('*') if p.is_file())
files.extend((p,Path(p.name)) for p in OUT.iterdir() if p.suffix in ['.csv','.json','.md'] and p.is_file())
archive=OUT/'长沙_气象聚类雷达图与数据_完整包.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for src,dst in files:z.write(src,str(dst))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'checks':checks,'archive_file_n':len(files),'archive_bytes':archive.stat().st_size},ensure_ascii=False,indent=2))
