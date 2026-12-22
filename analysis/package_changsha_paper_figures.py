"""Verify and archive the fixed-version manuscript figure redraw."""

from pathlib import Path
import hashlib
from importlib.metadata import version
import json
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
from model_changsha_pm25_ozone import ROOT,SOURCE,write_csv
import pandas as pd

OUT=ROOT/'outputs/changsha_paper_figures_20261109'
FULL=ROOT/'outputs/changsha_shap_full_bootstrap_20261107'
LINK=ROOT/'outputs/changsha_cluster_linked_shap_20261107'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    meta=json.loads((OUT/'论文图重绘元数据.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'analysis/plot_changsha_paper_figures.py')==meta['script_sha256']
    for name,digest in meta['input_sha256'].items():assert sha(ROOT/name)==digest,name
    for name,digest in meta['output_sha256'].items():assert sha(OUT/name)==digest,name
    qa=json.loads((OUT/'最终图件核查.json').read_text(encoding='utf-8'))
    assert qa['all_pages_visually_reviewed'] and qa['PDF_fonts_embedded'] and qa['PDF_pages']==5
    assert qa['PDF_sha256']==sha(OUT/'长沙_Kmeans与原XGBoost_论文图.pdf')
    readme='''# 长沙K-means与原XGBoost论文图

本包针对前期季节K-means和2026-11-07原全量纯XGBoost重绘。所有35,646条站点日保留；标签与模型未重拟合；没有混用之后hybrid模型或OOF解释。

先看五页PDF、主要规律与论文表述.md、图注与使用边界.md。图1聚类气象特征；图2同类污染分布与归因；图3全量XGBoost摘要与依赖；图4类内RH/O3响应及已有100次重训带；图S1配对交互与样本支持。600dpi PNG可快速查看，TIFF适合投稿导入，SVG可编辑，PDF坐标与文字为矢量、密集散点栅格化。

论文图式参考.md给出已实际查看的ACP原图链接。包中不嵌入其他论文的图为研究结果。其源图缓存只在原工作目录source_reference中用于核对，不包含在此包。

解压保留analysis和outputs相对层级，安装requirements.txt后运行 python analysis/plot_changsha_paper_figures.py 可从保存源表、原SHAP及既有类内Bootstrap曲线重绘，不需重训。Windows字体使用微软雅黑和Times New Roman。环境表为本机交付时观测版本；跨系统字体需等价替换并重新检查排版。

原100次全局日期块重训的统计曲线与元数据附在原相对目录中，大型bootstrap_shap.npz不重复打包，因为重绘只读取已核验的聚合曲线。论文图并不新增交互项的Bootstrap不确定性。全量归因属于拟合样本解释，原版本的泛化证据需另读旧时间验证结果。

全部图件含原始量纲说明：浓度单位、O3是否MDA8以及Day气象统计口径仍需资料提供方核实。风速为原表U/V的矢量模。图S1按原源RH完整精度修正旧导出舍入影响的9条边界归箱，原模型与逐条配对值不变，稀疏最高RH/O3格仍只有10条7日。

所有归档源文件SHA256见文件校验清单.csv。规律证据独立核查.md记录全期与季内的反例，勿将SHAP贡献直接表述为化学因果或法规阈值。
'''
    (OUT/'结果包说明.md').write_text(readme,encoding='utf-8')
    requirements=''.join(f'{name}=={version(name)}\n' for name in ['numpy','pandas','scipy','matplotlib','xgboost','Pillow'])
    (OUT/'requirements.txt').write_text(requirements,encoding='utf-8')
    artifacts={}
    for path in OUT.iterdir():
        if path.is_file() and path.suffix not in {'.zip','.partial'} and path.name!='文件校验清单.csv':
            artifacts[path.relative_to(ROOT).as_posix()]=path
    for path in LINK.glob('*.csv'):
        artifacts[path.relative_to(ROOT).as_posix()]=path
    extra=[SOURCE,SOURCE.parent/'类别特征与占比.csv',SOURCE.parent/'分析与制图元数据.json',
           LINK/'分类SHAP计算元数据.json',FULL/'全样本_SHAP_weather_o3.csv',
           FULL/'全样本_湿度臭氧SHAP交互.csv',FULL/'bootstrap_shap_metadata.json',
           FULL/'模型/weather_o3_full.ubj',ROOT/'analysis/plot_changsha_paper_figures.py',
           ROOT/'analysis/package_changsha_paper_figures.py',ROOT/'analysis/model_changsha_pm25_ozone.py',
           ROOT/'analysis/met_benchmark_common.py']
    for path in extra:artifacts[path.relative_to(ROOT).as_posix()]=path
    manifest=pd.DataFrame([{'archive_path':name,'bytes':p.stat().st_size,'sha256':sha(p)}
                           for name,p in sorted(artifacts.items())])
    write_csv(manifest,OUT/'文件校验清单.csv')
    artifacts['文件校验清单.csv']=OUT/'文件校验清单.csv'
    archive=OUT/'长沙_Kmeans与XGBoost_论文图及统计包.zip'
    temp=archive.with_suffix('.zip.partial')
    with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(artifacts.items()):
            z.write(path,name,compress_type=ZIP_STORED if path.suffix in {'.png','.tiff','.pdf'} else ZIP_DEFLATED)
        z.writestr('README.md',readme)
        z.writestr('requirements.txt',requirements)
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for row in manifest.itertuples():assert hashlib.sha256(z.read(row.archive_path)).hexdigest()==row.sha256
    temp.replace(archive)
    print('PAPER_FIGURE_PACKAGE_VERIFIED',archive,archive.stat().st_size,len(manifest),'files',flush=True)


if __name__=='__main__':run()
