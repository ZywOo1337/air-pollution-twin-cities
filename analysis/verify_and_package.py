from pathlib import Path
import json
import hashlib
import zipfile
import shutil
import pandas as pd
import numpy as np
import openpyxl

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'/'changsha_o3_01a1a94b'
meta=json.loads((OUT/'analysis_metadata.json').read_text(encoding='utf-8'))
payload=json.loads((OUT/'workbook_payload.json').read_text(encoding='utf-8'))
book=OUT/'长沙O3_分季节聚类结果.xlsx'
assert book.is_file()
assert hashlib.sha256(Path(meta['source']).read_bytes()).hexdigest()==meta['source_sha256']
wb=openpyxl.load_workbook(book,read_only=True,data_only=True)
assert wb.sheetnames==['结果概览','模型比较','组别统计','逐条结果','站点占比','说明与核查']
details=list(wb['逐条结果'].iter_rows(min_row=6,max_row=35651,max_col=11,values_only=True))
assert len(details)==35646
assert [r[0] for r in details]==list(range(2,35648))
assert [r[3] for r in details]==[r[3] for r in payload['details']]
assert [r[2] for r in details]==[r[2] for r in payload['details']]
assert [r[6] for r in details]==[r[6] for r in payload['details']]
assert [r[9] for r in details]==[r[9] for r in payload['details']]
assert [r[1].strftime('%Y-%m-%d') for r in details]==[r[1] for r in payload['details']]
for i,s in enumerate(payload['summary'],6):
    assert wb['结果概览'].cell(i,2).value==s['记录数']
for i,g in enumerate(payload['groups'],6):
    value=wb['组别统计'].cell(i,5).value
    assert value is not None and np.isclose(value,g['占比'],atol=1e-12)
assert sum(bool(r[10]) for r in details)==2
wb.close()
allcsv=pd.concat([pd.read_csv(p) for p in sorted((OUT/'分季节数据').glob('*.csv'))]).sort_values('source_excel_row')
assert len(allcsv)==35646
assert allcsv.source_excel_row.is_unique
assert allcsv.CO3.tolist()==[r[3] for r in details]
for p in [OUT/'模型候选比较.csv',OUT/'冬季核查点敏感性.csv']:
    d=pd.read_csv(p).rename(columns={'最小硬分组人数':'最小硬分组记录数'})
    d.to_csv(p,index=False,encoding='utf-8-sig')
code=OUT/'复现代码'
code.mkdir(exist_ok=True)
for name in ['cluster_o3.py','supplement_stability.py']:
    shutil.copy2(ROOT/'analysis'/name,code/name)
shutil.copy2(ROOT/'analysis'/'requirements_o3.txt',code/'requirements.txt')
checks={'原始文件SHA256保持不变':True,'Excel逐条结果记录数':len(details),
        'CSV分季节合计记录数':len(allcsv),'逐条日期站点数值及标签一致':True,
        '组别占比公式缓存核对通过':True,'主分析保留核查点数':2,
        '季节记录数':allcsv.groupby('get_season').size().to_dict()}
(OUT/'交付核对.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
files=[(book,book.name),(OUT/'分析说明.md','分析说明.md'),(OUT/'复现说明.md','复现说明.md')]
for folder in ['分季节数据','图件','复现代码']:
    files.extend((p,str(Path(folder)/p.name)) for p in (OUT/folder).iterdir() if p.is_file())
for name in ['模型候选比较.csv','组别统计.csv','站点组别占比.csv','季节结果汇总.csv','日期块重抽样.csv',
             '随机初始化稳定性.csv','冬季核查点敏感性.csv','Kmeans日期块重抽样.csv','GMM多初始化复核.csv',
             '补充稳定性.json','analysis_metadata.json','model_parameters.json','交付核对.json']:
    files.append((OUT/name,str(Path('检验记录')/name)))
archive=OUT/'长沙O3_聚类完整结果.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for src,dest in files:
        z.write(src,dest)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)
print(json.dumps({'checks':checks,'archive_files':len(files),'archive_bytes':archive.stat().st_size,'workbook_bytes':book.stat().st_size},ensure_ascii=False,indent=2))
