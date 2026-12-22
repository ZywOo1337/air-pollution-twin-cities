from pathlib import Path
import hashlib,json,zipfile,shutil
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'changsha_speed_direction_corrected_20261105'
meta=json.loads((OUT/'修正版分析元数据.json').read_text(encoding='utf-8'))
source=Path(meta['source'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==meta['source_sha256']
raw=pd.read_excel(source)
data=pd.read_csv(OUT/'长沙全部站点_风速风向转换及聚类.csv',float_precision='round_trip')
assert len(data)==len(raw)==35646 and data.Site.nunique()==10
assert data.source_excel_row.tolist()==list(range(2,35648))
for col in raw:
    if col=='Date':assert data[col].tolist()==pd.to_datetime(raw[col]).dt.strftime('%Y-%m-%d').tolist()
    elif pd.api.types.is_numeric_dtype(raw[col]):assert np.array_equal(data[col].to_numpy(),raw[col].to_numpy()),col
    else:assert data[col].tolist()==raw[col].tolist(),col
assert np.array_equal(data.Wind_speed,np.hypot(data.Day_U10,data.Day_V10))
assert np.allclose(data.Wind_from_deg,np.degrees(np.arctan2(-data.Day_U10,-data.Day_V10))%360,atol=1e-12)
assert data.Wind_from_deg.between(0,360,inclusive='left').all()
for p in meta['profiles']:
    g=data[(data.get_season==p['season'])&(data.Met_cluster==p['cluster'])]
    assert len(g)==p['n'] and g.Site.nunique()==10
    assert np.isclose(g.Wind_speed.mean(),p['WS_mean'],atol=1e-12)
    assert np.isclose(g.Day_BLH.mean(),p['BLH_mean'],atol=1e-10)
    assert np.isclose(sum(p[f'p_{s}'] for s in ['N','NE','E','SE','S','SW','W','NW']),1)
figures=OUT/'修正版图件'
assert len(list(figures.glob('*.pdf')))==4
for p in figures.glob('*.png'):
    with Image.open(p) as im:
        assert all(abs(d-600)<.1 for d in im.info['dpi'])
        r,g,b=im.convert('RGB').split()
        assert ImageChops.difference(r,g).getbbox() is None
        assert ImageChops.difference(r,b).getbbox() is None
for p in figures.glob('*.pdf'):
    reader=PdfReader(p);assert len(reader.pages)==1
    text=reader.pages[0].extract_text().lower()
    assert 'u10' not in text and 'v10' not in text and 'u_10' not in text and 'v_10' not in text
    for ref in reader.pages[0]['/Resources']['/Font'].get_object().values():
        font=ref.get_object();descendants=font.get('/DescendantFonts',[])
        descriptions=[r.get_object().get('/FontDescriptor') for r in descendants] or [font.get('/FontDescriptor')]
        assert all(d is not None and any(k in d.get_object() for k in ['/FontFile','/FontFile2','/FontFile3']) for d in descriptions)
for p in figures.glob('*.tif'):
    with Image.open(p) as im:assert im.mode=='L' and im.tag_v2[259]==5
code=OUT/'复现代码';code.mkdir(exist_ok=True)
for f in ['met_speed_direction.py','met_radar.py']:
    shutil.copy2(ROOT/'analysis'/f,code/f)
shutil.copy2(ROOT/'analysis'/'requirements_o3.txt',code/'requirements.txt')
readme='''# 长沙风速、方位与边界层聚类修正版

本目录为按用户更正后需求重新计算的结果：先转换合成风速和气象来向，再使用风速、圆周风向、BLH聚类。主模型不使用U/V风分量；修正版图件也没有U/V坐标轴。全部10个站点35,646条记录均纳入，未做站点平均。

建议先看“长沙_风速风向边界层_特征雷达图”：两个物理量轴为归一化风速和BLH，八个方向轴为各类来向占比。八方位轴是分类比例轴，其图上角度不是地理方位。

“长沙_实际方位风速_气象聚类图”另以真实罗盘方位表示来向、半径表示合成风速，图例列出每类BLH、占比与方向集中度R。夏季C1来向分散，不画具有误导性的单一方向射线，相关全部记录仍计入模型和八方位分布。

图件提供中文、英文各两张，均含矢量PDF、SVG和600 dpi PNG；中文另有灰度LZW TIFF。PDF已嵌入字体。方法、完整原尺度中心和可引用图注见“修正版方法与图注.md”。

## 复现

使用Python 3.12和Windows字体（微软雅黑、Times New Roman）：

```powershell
python -m pip install -r .\\复现代码\\requirements.txt
python .\\复现代码\\met_speed_direction.py --source "你的原始数据.xlsx" --out ".\\重新计算结果" --stage all --bootstrap 30
```

运行入口是met_speed_direction.py；met_radar.py仅提供已核验的通用距离评分、日期抽样和绘图样式辅助函数。CSV保留原始全部字段以及转换后的Wind_speed、Wind_from_deg、Wind_from_sector和新类别Met_cluster，可按source_excel_row或站点—日期追溯。

当前只分析长沙；没有使用、生成或推断北京数据。Day列的时间聚合口径仍待确认，合成风速不能自动视为逐小时标量风速的日平均；有关局限和敏感性结果已写入方法说明。
'''
(OUT/'使用说明.md').write_text(readme,encoding='utf-8')
checks={'all_10_sites_included':True,'record_n':len(data),'original_fields_preserved':True,'source_unchanged':True,
        'speed_and_bearing_conversion_verified':True,'physical_inputs':meta['physical_inputs'],
        'new_season_K':{s['season']:s['K'] for s in meta['summaries']},'all_png_monochrome_600dpi':True,
        'pdf_fonts_embedded':True,'no_UV_figure_axes':True,'summer_diffuse_cluster_not_drawn_as_single_bearing':True}
(OUT/'交付核对.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
files=[p for p in OUT.iterdir() if p.suffix in ['.csv','.json','.md'] and p.is_file()]
files+=list(figures.glob('*'))+[p for p in code.iterdir() if p.is_file()]
archive=OUT/'长沙_风速方位及BLH聚类_修正版完整包.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,str(p.relative_to(OUT)))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'checks':checks,'archive_bytes':archive.stat().st_size,'archive_files':len(files)},ensure_ascii=False,indent=2))
