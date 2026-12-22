"""Archive the completed model revisions with verified inputs and code."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from model_changsha_pm25_ozone import ROOT, SOURCE, load_records, write_csv
from preflight_changsha_improvement_cache import check
import pandas as pd


OUT = ROOT / 'outputs/changsha_model_improvement_20261108'
PDF = OUT / '长沙_模型缺陷诊断与改进实验报告.pdf'
OLD = ROOT / 'outputs/changsha_episode_analysis_20261108/模型验证'
EXCEL = Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-11/CS_airmet_new_PMMDA8CONO2SO2.xlsx')
EXCEL_SHA = 'dbc6f9e6a7ec9c8b375b15b60e53a9628a42e71545cf9183b277f3a18e52c810'
SOURCE_SHA = 'aff6990107b81e4a96bf2be334ccbd88c557bae9bb9bb49d8c868371c42f4b17'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    assert sha(SOURCE) == SOURCE_SHA and sha(EXCEL) == EXCEL_SHA
    check(OUT / '改进验证')
    qa = json.loads((OUT / '最终图件核查.json').read_text(encoding='utf-8'))
    assert qa['all_pages_visually_reviewed'] and qa['PDF_fonts_embedded']
    assert qa['PDF_sha256'] == sha(PDF) and qa['PDF_pages'] == 12
    figures = list((OUT / '图件').glob('*.png'))
    assert len(figures) == 12
    data = load_records(SOURCE)
    results = OUT / '结果汇总'
    meta = json.loads((results/'共同样本比较元数据.json').read_text(encoding='utf-8'))
    for name, expected in meta['output_sha256'].items():
        assert sha(results/name) == expected, name
    predictions = pd.read_csv(results/'共同样本全部模型预测.csv')
    keys = ['source_excel_row', 'Site', 'Date']
    assert len(predictions) == 24974 and not predictions.duplicated(keys).any()
    assert set(predictions.source_excel_row).issubset(set(data.source_excel_row))
    assert predictions.Site.nunique() == 10
    intervals = pd.read_csv(results/'固定OOF误差_配对日期块区间.csv')
    assert len(intervals) == 580
    dependencies = {name:version(name) for name in
                    ['numpy','pandas','scipy','matplotlib','xgboost','scikit-learn','joblib','openpyxl']}
    dependencies['python'] = sys.version.split()[0]
    (OUT/'交付时依赖版本.json').write_text(json.dumps(dependencies,ensure_ascii=False,indent=2),encoding='utf-8')
    readme = '''# 长沙模型改进实验结果包

先读 outputs/changsha_model_improvement_20261108 中的12页PDF、模型改进完整说明与论文写法.md及给导师的模型改进结果.csv。

所有35,646条源站点日记录保留。24,974条为2018—2024研究年的逐年时间外预测；最早10,672条承担训练起步。各模型在完全相同记录上评价。PDF如实展示总体收益、高值段恶化、年度差异、训练高值加权和受约束混合的权衡。

本次属于查看旧回测结果后的方法改进。历史内层选参不使用外年标签，但后验方法设计的结果仍需新增年份或北京数据进一步验证。原生预测与非负输出敏感性分别保留；贡献对应原生预测。污染物单位和日内统计口径待确认。

本包包含新实验原始预测、全部内层曲线、外年已存模型、10种子逐条输出、两类解释、旧年度验证参照、最初原始XLSX及Kmeans标签CSV。旧模型的全量100次Bootstrap不是本次改进管线的不确定性结果，故未重复打包旧大数组；它仍在原项目旧版本目录。

复现运行顺序与版本锁定.md记录实际命令、调用数及版本。解压保留根目录的analysis和outputs层级；标准库脚本verify_archive.py可核查文件校验清单.csv。requirements.txt为交付时实际观测版本，不是完整环境的跨平台锁文件。Windows图件使用微软雅黑和Times New Roman。

运行记录保留原始E盘绝对路径，不重写历史协议或起始哈希。原路径下再次复用主实验缓存前，必须先运行 analysis/preflight_changsha_improvement_cache.py。迁移目录后，先用归档相对路径清单校验；若重训练应在新输出目录执行，避免将路径改变后重新生成的配置冒充原配置。不要为了通过校验改写历史运行证据。

原始Excel副本在 inputs/CS_airmet_new_PMMDA8CONO2SO2.xlsx；计算主输入保持原相对路径 outputs/changsha_kmeans_for_advisor_annotated_20261106/长沙全部站点_Kmeans聚类结果.csv。读取原始Excel的审计脚本可通过其--excel参数指向该副本。报告中的原聚类标签未作为预测输入。
'''
    (OUT/'结果包说明.md').write_text(readme,encoding='utf-8')
    audit = {'status':'PASS','source_records':len(data),'source_sites':data.Site.nunique(),
             'OOF_records':len(predictions),'warmup_records':len(data)-len(predictions),
             'outer_years':list(range(2018,2025)),'paired_interval_rows':len(intervals),
             'source_excel_sha256':EXCEL_SHA,'source_labels_sha256':SOURCE_SHA,
             'PDF_sha256':sha(PDF),'PDF_pages':12,'PNG_count':12,
             'QA_metadata_sha256':sha(OUT/'最终图件核查.json'),
             'all_raw_predictions_retained':True,'post_hoc_method_revision':True,
             'archive_scope':'New model-improvement experiments and required prior reference artifacts; no old bootstrap array duplicated.'}
    (OUT/'交付核对.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    artifacts = {}
    for folder in [OUT, OLD, ROOT/'outputs/changsha_episode_analysis_20261108/质控']:
        for path in folder.rglob('*'):
            if (path.is_file() and 'tmp_pdf_qa' not in path.parts and '__pycache__' not in path.parts
                    and path.suffix not in {'.zip','.partial','.pyc'} and path.name!='文件校验清单.csv'):
                artifacts[path.relative_to(ROOT).as_posix()] = path
    cluster = SOURCE.parent
    for name in ['长沙全部站点_Kmeans聚类结果.csv','类别特征与占比.csv','分析与制图元数据.json',
                 '季节模型指标.csv','全部站点纳入与类别计数.csv','方法与图注.md',
                 '长沙_Kmeans分季节聚类_导师汇报_标注版.pdf']:
        path=cluster/name
        artifacts[path.relative_to(ROOT).as_posix()]=path
    schema=ROOT/'outputs/changsha_pm25_ozone_model_20261106/建模元数据.json'
    artifacts[schema.relative_to(ROOT).as_posix()]=schema
    for path in (ROOT/'analysis').glob('*'):
        if path.is_file() and path.suffix in {'.py','.txt','.mjs'}:
            artifacts[path.relative_to(ROOT).as_posix()]=path
    artifacts['inputs/CS_airmet_new_PMMDA8CONO2SO2.xlsx']=EXCEL
    manifest=pd.DataFrame([{'archive_path':name,'bytes':path.stat().st_size,'sha256':sha(path)}
                           for name,path in sorted(artifacts.items())])
    write_csv(manifest,OUT/'文件校验清单.csv')
    artifacts['文件校验清单.csv']=OUT/'文件校验清单.csv'
    archive=OUT/'长沙_模型改进实验完整结果包_20261108.zip'
    temporary=archive.with_suffix('.zip.partial')
    verifier='''import csv, hashlib\nfrom pathlib import Path\nroot=Path(__file__).resolve().parent\nwith (root/'文件校验清单.csv').open(encoding='utf-8-sig',newline='') as f:\n    rows=list(csv.DictReader(f))\nfor row in rows:\n    path=root/row['archive_path']\n    assert path.stat().st_size==int(row['bytes']),row['archive_path']\n    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],row['archive_path']\nprint('ARCHIVE_MANIFEST_PASS',len(rows))\n'''
    with ZipFile(temporary,'w',compression=ZIP_DEFLATED,compresslevel=6) as package:
        for name,path in sorted(artifacts.items()):
            compression=ZIP_STORED if path.suffix in {'.pdf','.png','.xlsx','.gz'} else ZIP_DEFLATED
            package.write(path,name,compress_type=compression)
        package.writestr('README.md',readme)
        package.writestr('requirements.txt',''.join(f'{name}=={value}\n' for name,value in dependencies.items() if name!='python'))
        package.writestr('verify_archive.py',verifier)
    with ZipFile(temporary) as package:
        assert package.testzip() is None
        for row in manifest.itertuples():
            assert hashlib.sha256(package.read(row.archive_path)).hexdigest()==row.sha256
    temporary.replace(archive)
    print('IMPROVEMENT_DELIVERY_VERIFIED',archive,archive.stat().st_size,'manifest_files',len(manifest),flush=True)


if __name__=='__main__':
    run()
