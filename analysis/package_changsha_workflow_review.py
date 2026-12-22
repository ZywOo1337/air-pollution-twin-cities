"""Seal the review, checks, explicit future plan and small reproduction inputs."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED

from model_changsha_pm25_ozone import ROOT,SOURCE,pd,write_csv

OUT=ROOT/'outputs/changsha_workflow_review_20261111'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    expected={'source':'aff6990107b81e4a96bf2be334ccbd88c557bae9bb9bb49d8c868371c42f4b17',
              'excel':'dbc6f9e6a7ec9c8b375b15b60e53a9628a42e71545cf9183b277f3a18e52c810'}
    assert sha(SOURCE)==expected['source']
    plan_meta=json.loads((OUT/'方案文档来源.json').read_text(encoding='utf-8'))
    plan=Path(plan_meta['source'])
    assert sha(plan)==plan_meta['sha256']
    excel=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-11/CS_airmet_new_PMMDA8CONO2SO2.xlsx')
    assert sha(excel)==expected['excel']
    for filename in ['总复盘生成元数据.json','双污染物状态复核元数据.json']:
        meta=json.loads((OUT/filename).read_text(encoding='utf-8'))
        for name,digest in meta['output_sha256'].items():assert sha(OUT/name)==digest,name
    audit=json.loads((OUT/'数据与性能独立审计.json').read_text(encoding='utf-8'))
    assert len(audit['checks'])==15 and all(r['status']=='PASS' for r in audit['checks'])
    detail=pd.read_csv(OUT/'复核_全部35646行双污染物状态.csv')
    summary=pd.read_csv(OUT/'复核_各季气象类四状态频数.csv')
    assert len(detail)==35646 and detail.source_excel_row.is_unique and len(summary)==512
    compare=json.loads((OUT/'过程诊断重放/与原诊断表独立对照.json').read_text(encoding='utf-8'))
    assert all(r['all_values_exactly_equal'] and r['byte_identical'] for r in compare['compared'])
    notes='''# 长沙完整实验复盘与下一步方案

先读 outputs/changsha_workflow_review_20261111/完整实验复盘与下一步建议.md。

下一阶段预定义实验方案.md是尚未训练的新阶段建议；数据与性能独立审计.md、聚类与归因证据审查.md和原始文献与下一步设计.md分别提供独立核查和文献依据。本次0新增模型fit，补做的是四状态统计和原过程诊断重放；新旧数据/模型/图件版本不混用。

四状态全部35646行、512组汇总采用已用相对高值定义，不是法规超标；未来预测标签需另按训练参考定义。过程重放的三个CSV与旧表字节一致，但不填补旧2792筛选源码丢失的历史快照。

本包包含复盘结论、审计记录、补充状态表、重放表、研究方案原件副本、冻结源标签和重建本次补充统计/文字报告所需的小量旧输入及脚本。不重复打包全部训练模型与100次Bootstrap数组。已完成模型完整包仍在原工作目录 outputs/changsha_model_improvement_20261108/长沙_模型改进实验完整结果包_20261108.zip，原全量阈值及图件另见各旧目录。

保留analysis与outputs相对层级，装requirements.txt可执行 analysis/audit_changsha_compound_states_review.py 和 analysis/write_changsha_workflow_review.py 重建本次新增频数与总结。完整独立审计的核查范围和未核事项明确记录，不能把本包当作从原始机构重新下载与校准认证的证据。

原DOCX按全部正文25段读取，并核查无表、绘图、修订和注释。捆绑renderer缺LibreOffice无法完成页级视觉渲染；本轮只审研究内容，不评价原排版。原文件未改。

原文件的绝对来源保留在元数据，归档内相对路径及SHA256见文件校验清单.csv。本包不包含未执行的O3新目标、ALE、新阈值、北京或WRF结果。
'''
    (OUT/'复盘材料使用说明.md').write_text(notes,encoding='utf-8')
    facts={'review_date':'2026-11-11','source_sha256':sha(SOURCE),'original_excel_sha256':sha(excel),
           'plan_sha256':sha(plan),'source_rows':35646,'source_sites':10,'OOF_rows':24974,
           'independent_audit_PASS_checks':15,'new_state_summary_rows':512,'replayed_diagnostic_tables':3,
           'new_model_fits':0,'old_outputs_modified':False,'next_stage_models_status':'not trained in this review',
           'review_renderer_limit':'DOCX body fully read; bundled renderer unavailable without LibreOffice; no layout claim.'}
    (OUT/'交付核对.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
    artifacts={}
    for p in OUT.rglob('*'):
        if p.is_file() and 'tmp_document_review' not in p.parts and p.suffix not in {'.zip','.partial'} and p.name!='文件校验清单.csv':
            artifacts[p.relative_to(ROOT).as_posix()]=p
    paths=[SOURCE,SOURCE.parent/'类别特征与占比.csv',
           ROOT/'outputs/changsha_model_improvement_20261108/结果汇总/总体年季类别站点与高值段误差.csv',
           ROOT/'outputs/changsha_model_improvement_20261108/结果汇总/固定OOF误差_配对日期块区间.csv',
           ROOT/'outputs/changsha_model_improvement_20261108/结果汇总/训练P90高值段_配对日期块区间.csv',
           ROOT/'outputs/changsha_episode_analysis_20261108/个例筛选/逐站逐日判定.csv',
           ROOT/'outputs/changsha_episode_analysis_20261108/质控/需核查的原始站点记录.csv']
    for name in ['audit_changsha_compound_states_review.py','write_changsha_workflow_review.py',
                 'package_changsha_workflow_review.py','model_changsha_pm25_ozone.py']:
        paths.append(ROOT/'analysis'/name)
    for p in paths:artifacts[p.relative_to(ROOT).as_posix()]=p
    artifacts['inputs/老师研究方案原件.docx']=plan
    manifest=pd.DataFrame([{'archive_path':name,'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(artifacts.items())])
    write_csv(manifest,OUT/'文件校验清单.csv')
    artifacts['文件校验清单.csv']=OUT/'文件校验清单.csv'
    archive=OUT/'长沙_完整实验复盘与下一步方案_20261111.zip'
    temp=archive.with_suffix('.zip.partial')
    with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in sorted(artifacts.items()):z.write(p,name,compress_type=ZIP_STORED if p.suffix in {'.docx','.png','.pdf'} else ZIP_DEFLATED)
        z.writestr('README.md',notes)
        z.writestr('requirements.txt',''.join(f'{name}=={version(name)}\n' for name in ['numpy','pandas','xgboost']))
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for row in manifest.itertuples():assert hashlib.sha256(z.read(row.archive_path)).hexdigest()==row.sha256
    temp.replace(archive)
    print('WORKFLOW_REVIEW_PACKAGE_VERIFIED',archive,archive.stat().st_size,'manifest_files',len(manifest),flush=True)


if __name__=='__main__':run()
