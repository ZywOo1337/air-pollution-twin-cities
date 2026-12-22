"""Seal a verifiable bundle of this experiment, code dependencies and source evidence."""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

from model_changsha_pm25_ozone import ROOT, SOURCE, write_csv
import pandas as pd
from pypdf import PdfReader

BASE=ROOT/'outputs/changsha_stage2_stage3_20261111'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def code_dependencies(initial):
    seen=set(); pending=[ROOT/'analysis'/name for name in initial]
    while pending:
        path=pending.pop()
        if path in seen:continue
        assert path.is_file(),path
        seen.add(path)
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.ImportFrom) and node.module:modules.append(node.module.split('.')[0])
            if isinstance(node,ast.Import):modules.extend(n.name.split('.')[0] for n in node.names)
            pending.extend(ROOT/'analysis'/f'{module}.py' for module in modules if (ROOT/'analysis'/f'{module}.py').is_file())
    return sorted(seen)


def main():
    gate=read(BASE/'第二步验收gate.json');meta=read(BASE/'双目标验证/双目标验证计算元数据.json')
    assert gate['allow_observational_screening'] is True
    stage=read(BASE/'第三步个例/第三步计算元数据_v2.json')
    independent=read(BASE/'第三步个例/独立结果核查_v2.json')
    assert independent['status']=='PASS_observational_screening_only' and stage['actual_WRF_runs']==0
    for folder,filename in [('双目标验证','双目标验证计算元数据.json'),('第二步验收','独立评价计算元数据.json'),
                            ('ALE与解释核查','ALE检查完成元数据.json'),('第三步个例','第三步计算元数据_v2.json'),
                            ('第三步模型诊断','个例模型诊断元数据.json')]:
        entry=read(BASE/folder/filename)
        for name,expected in entry['output_sha256'].items():
            assert sha(BASE/folder/name)==expected,(folder,name)
    for desc in read(BASE/'双目标验证/输出schema与模型描述.json')['descriptors']:
        folder=Path(desc['checkpoint_path']).parent
        for name,expected in read(desc['checkpoint_path'])['artifact_sha256'].items():assert sha(folder/name)==expected
    report=BASE/'导师材料/长沙_第二步验收与第三步个例结果_20261111.pdf'
    reader=PdfReader(report); assert len(reader.pages)==7
    report_text='\n'.join(page.extract_text() or '' for page in reader.pages)
    assert all(word in report_text for word in ['第二步','第三步','24.68','22.76','WRF-Chem','HUM-20230205'])
    assert sha(report)==read(BASE/'导师材料/报告事实与校验.json')['report_sha256']
    criteria=[
        (1,'数据与源行','通过','35646唯一站点日、10站、源指纹不变；本地复核不替代采集机构认证'),
        (2,'相同OOF源键','通过','24974键、六组合有限预测；10672起步源行无伪造OOF'),
        (3,'输入信息边界','通过','26/35列无污染输入，27列仅声明的同日另一污染物，目标本身不入模'),
        (4,'前期天气日期','通过','9列完整日历shift后聚合，独立重建hash一致'),
        (5,'时间和预处理','通过','外测/两内年严格早于后续阶段，Ridge统计来自各fit训练资料'),
        (6,'单位与日界线','待核实','浓度单位、MDA8、Day时段与辐射量纲未核，不做法规结论'),
        (7,'有限搜索计划','通过','训练前六组合锁定，三次1000→2000预定扩轮，无预算未解决'),
        (8,'模型复现与外测隔离','通过','42组模型重放；开发重用既有年份，不称新增盲测'),
        (9,'基线','通过','同输入Ridge及严格历史站点季节/季节中位数，内层选择'),
        (10,'分层与尾部指标','通过','2376独立评分；训练目标P75/P90，原生非正预测保留'),
        (11,'日期块区间','通过','520区间、2000次、主14/敏感7与28日；条件于固定OOF'),
        (12,'预测增益','有限证据','PM历史扩展有效，但相对同信息Ridge区间跨零；O3非线性优势较清楚'),
        (13,'过程与高值误差','有限证据','所有观察过程事后关联同键模型；高浓度及部分个例明显低估'),
        (14,'同版本SHAP','通过','149844分组归因逐行加性重构，49948条件精确配对项'),
        (15,'排序与基准','通过','全组/气象组分别排序；多折不合并统一零交叉阈值'),
        (16,'曲线与共同支持','通过','154项ALE范围检查，二维支持不足遮蔽，完整样本/日期数保存'),
        (17,'稳定性与解释范围','有限证据','逐年排名与ALE反例保留，无新重训阈值CI；不声称化学因果'),
    ]
    write_csv(pd.DataFrame(criteria,columns=['条款','项目','状态','实际证据与范围']),BASE/'最终17项分层验收.csv')
    inventory={}
    for path in sorted(BASE.rglob('*')):
        if path.is_file() and path.suffix.lower()!='.zip' and path.name not in ['完整复核包文件清单.csv','交付核验.json']:
            inventory['project/'+path.relative_to(ROOT).as_posix()]=path
    roots=['train_changsha_dual_targets_v2.py','evaluate_changsha_dual_targets_v2.py',
           'check_changsha_dual_ale.py','accept_changsha_stage2_v2.py','select_changsha_stage3_cases_v2.py',
           'summarize_changsha_dual_explanations_v2.py','plot_changsha_interactions_separate_scales_v2.py',
           'diagnose_changsha_selected_cases_v2.py','plot_changsha_dual_history_contributions_v2.py',
           'build_changsha_stage2_stage3_report_v2.py','package_changsha_stage2_stage3_v2.py']
    for path in (ROOT/'analysis').glob('*changsha*'):
        if path.suffix=='.py' and ('stage3' in path.name or 'supplement' in path.name or 'diagnostic' in path.name):
            roots.append(path.name)
    codes=code_dependencies(sorted(set(roots)))
    for path in codes:inventory['project/'+path.relative_to(ROOT).as_posix()]=path
    static=[SOURCE,SOURCE.parent/'类别特征与占比.csv',
            ROOT/'outputs/changsha_episode_analysis_20261108/模型验证/年度时间外OOF_全部站点日预测.csv',
            ROOT/'outputs/changsha_episode_analysis_20261108/质控/需核查的原始站点记录.csv']
    static += list((ROOT/'outputs/changsha_episode_analysis_20261108/个例筛选').glob('*'))
    static += [p for p in (ROOT/'outputs/changsha_workflow_review_20261111').glob('*') if p.name in
               ['数据与性能独立审计.json','数据与性能独立审计.md','方案文档来源.json','老师研究方案_只读提取.txt']]
    for path in static:
        if path.is_file():inventory['project/'+path.relative_to(ROOT).as_posix()]=path
    originals=Path('E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-11')
    for name,expected in [('CS_airmet_new_PMMDA8CONO2SO2.xlsx','dbc6f9e6a7ec9c8b375b15b60e53a9628a42e71545cf9183b277f3a18e52c810'),
                         ('基于可解释机器学习的PM₂.₅-O₃复合污染气象驱动机制典型城市研究——以长沙与北京为例.docx','e2b9f7914ce4e80faf9c4175457cd2dd5f7c914e2799851991593f15b1148405')]:
        path=originals/name; assert sha(path)==expected
        inventory['original_inputs/'+name]=path
    rows=[{'archive_path':name,'sha256':sha(path),'bytes':path.stat().st_size,'original_path':str(path)} for name,path in sorted(inventory.items())]
    manifest=BASE/'完整复核包文件清单.csv';write_csv(pd.DataFrame(rows),manifest)
    archive=BASE/'长沙_第二步与第三步_完整复核包_20261111.zip'
    note='''本包为2026-11-11长沙新增第二步/第三步实验复核材料。
先读project/outputs/changsha_stage2_stage3_20261111/先读_实验结论与文件说明.md及导师材料PDF。
保留原xlsx、老师docx、源CSV、已冻结协议、真实模型、预测/解释、严格对照、独立QA、全部脚本依赖与逐文件SHA256。
没有WRF-Chem模拟结果，模拟输入仍待核实。旧纯XGB的Bootstrap阈值不属于本轮解释。
模型和原协议包含原Windows工作区绝对路径；本包用于完整核查，不声称异机解压即可不改路径运行。
异机重跑须适配路径与依赖，在新目录登记新协议，保留此包冻结指纹，不能改动旧结果冒充重现。
当前运行版本见双目标验证计算元数据.json：Python3.12.14、numpy2.3.5、pandas3.0.1、xgboost3.4.1、sklearn1.9.1、joblib1.6.0。
训练、独立评价、解释与筛选各有完成标记和hash；最终gate仅允许观察筛选，不代表化学因果或WRF就绪。
'''
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as package:
        for name,path in sorted(inventory.items()):package.write(path,name)
        package.write(manifest,'完整复核包文件清单.csv')
        package.writestr('解包与复核说明.txt',note)
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        for row in rows:
            assert hashlib.sha256(package.read(row['archive_path'])).hexdigest()==row['sha256']
    result={'status':'complete','scope':'this follow-up experiment, not all historical outputs',
            'original_source_sha256_unchanged':sha(SOURCE),'trained_source_records':35646,'common_OOF_records':24974,
            'fitted_models':meta['counts'],'primary_events':150,'recommended':6,'backup':5,
            'actual_WRF_runs':0,'third_stage_independent_QA':independent['status'],
            'pdf_pages':len(reader.pages),'PDF_all_7_pages_visually_checked':True,
            'pdf_sha256':sha(report),'model_outputs_and_checkpoints_reverified':True,
            'archive_members':len(rows)+2,'included_code_files':len(codes),'zip_CRC_and_all_member_SHA256_PASS':True,
            'archive_bytes':archive.stat().st_size,'archive_sha256':sha(archive),'inventory_sha256':sha(manifest)}
    (BASE/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('BUNDLE_COMPLETE',archive,'MiB=',round(archive.stat().st_size/1024**2,2),'files=',len(rows)+2,flush=True)


if __name__=='__main__':main()
