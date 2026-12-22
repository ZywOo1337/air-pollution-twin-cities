"""Package verified publication figures, MATLAB sources and numerical evidence.

Large native training caches and full row-level arrays remain in the original
experiment directory. This is a figure/data package, not a replacement for it.
"""
from pathlib import Path
import json,hashlib,csv,io
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/beijing_optimization_20261117'
OLD=ROOT/'outputs/beijing_analysis_20261116'
DEST=OUT/'北京模型优化图件_含MATLAB源图与作图数据.zip'

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def one(frame,**filters):
    keep=pd.Series(True,index=frame.index)
    for key,value in filters.items():keep &= frame[key].eq(value)
    z=frame.loc[keep];assert len(z)==1,(filters,len(z))
    return z.iloc[0]

def facts():
    forward=pd.read_csv(OUT/'evaluation/metrics_all_groups.csv')
    historical=pd.read_csv(OUT/'blocked_interpolation/evaluation/metrics_all_groups.csv')
    headers='| 模型与验证任务 | N | R² | RMSE | MAE | 偏差 |\n| --- | ---: | ---: | ---: | ---: | ---: |'
    lines=['# 北京模型实验事实汇总','',
        '研究期为2015年3月至2025年2月。127225条源站点日全部保留，模型按各目标质量控制后的有效标签使用数据。',
        '历史留月块重建与跨年向前验证分开报告。所有误差单位为μg/m³，偏差为预测减观测。','',headers]
    records=[]
    definitions=[('old_CPU','CPM__weather','xgb_global','原PM气象模型 跨年'),
                 ('new_CUDA','CPM__weather__shared39','uniform','新PM等权气象 跨年'),
                 ('new_CUDA','CPM__weather__shared39','selected','新PM内层选择 跨年'),
                 ('new_CUDA','CPM__weather__four_season_models','selected','真正分季PM 跨年'),
                 ('new_CUDA','CPM__weather__physics47','selected','47项物理PM 跨年'),
                 ('new_CUDA','CO3__weather__shared39','uniform','新O3等权气象 跨年')]
    for origin,context,strategy,label in definitions:
        v=one(forward,origin=origin,context=context,strategy=strategy,
              cohort='all_route_valid_OOF',scope='all',group='all')
        records.append((label,v))
    for context,label in [('CPM__weather__shared39','PM气象 历史留月块'),
                           ('CO3__weather__shared39','O3气象 历史留月块'),
                           ('CPM__conditional_O3__shared39','PM加O3 历史留月块'),
                           ('CPM__chemical_controls','PM加三气体 历史留月块'),
                           ('CPM__chemical_plus_O3','PM加三气体及O3 历史留月块'),
                           ('CPM__weather__physics44','PM扩散44项 历史留月块'),
                           ('CPM__weather__physics47','PM物理47项 历史留月块')]:
        v=one(historical,context=context,family='XGBoost',cohort='all_eligible_source',scope='all',group='all')
        records.append((label,v))
    for label,v in records:
        lines.append(f'| {label} | {int(v.n):,} | {v.R2:.4f} | {v.RMSE:.3f} | {v.MAE:.3f} | {v.bias:+.3f} |')
    lines += ['', '## 同键信息增量', '',
              '下表差值为参考模型RMSE减新模型RMSE，区间来自2000次14日完整日期块抽样固定留出预测。', '',
              '| 对照 | N | RMSE差值 | 95%区间 |','| --- | ---: | ---: | --- |']
    gains=pd.read_csv(OUT/'blocked_interpolation/evaluation/paired_gain_CI.csv')
    for contrast,target,cohort,label in [
        ('weather_beyond_calendar_and_site','CPM','all_eligible_source','PM气象相对日期站点'),
        ('weather_beyond_calendar_and_site','CO3','all_eligible_source','O3气象相对日期站点'),
        ('same_day_O3_conditional_increment','CPM','paired_PM_O3_full_115891','同日O3条件路线相对气象'),
        ('O3_increment_after_chemical_controls','CPM','paired_PM_O3_full_115891','三气体背景下加入O3'),
        ('physics44_vs_weather','CPM','all_eligible_source','扩散44项相对39项'),
        ('physics47_vs_weather','CPM','all_eligible_source','物理47项相对39项')]:
        v=one(gains,contrast=contrast,target=target,cohort=cohort,scope='all',group='all',block_days=14)
        lines.append(f'| {label} | {int(v.n):,} | {v.RMSE_gain:+.3f} | [{v.RMSE_gain_lo95:+.3f}, {v.RMSE_gain_hi95:+.3f}] |')
    lines += ['', '气象主模型使用118344个有效PM标签；同日O3及三气体对照使用115891个PM/O3共同有效标签。第一项O3路线差异同时涉及训练可用队列变化；三气体有无O3的训练与测试队列均一致。', '',
              '## 100次真实重拟合', '']
    protocol=read(OUT/'retrospective_bootstrap/protocol.json');choice=protocol['choice']
    audit=read(OUT/'retrospective_bootstrap/bootstrap_audit.json')
    lines += [f'固定参数为depth={choice["depth"]}，child_weight={choice["child"]}，{choice["rounds"]}轮，{choice["policy"]}。',
              f'独立审计确认实际重新拟合{audit["actual_refits"]}次，每次解释115891条固定参考行。',
              '20箱为主、15及25箱作分辨率敏感性，原8个气象类别保持固定。所有无根、多根和未达到80/100匹配的结果保留。', '',
              '## 类别与个例', '',
              '气象类别与旧K-means完全一致；类别内双目标归因统一115891条有效记录。PM冬季C1的RH与边界层高度均居前，首位随评价时段变化；O3八类的首位均为气温。',
              '原观测锁定日期保持不变：2015-07-12为固定阈值联合高值主候选，2018-07-31为备选，2023-06-15与2023-09-04为强臭氧背景的相对双高参照。第三步形成WRF-Chem个例清单，本次没有运行WRF-Chem。', '',
              '## 文件范围', '',
              '压缩包提供MATLAB源图FIG、600dpi PNG、矢量PDF与SVG、作图CSV、关键独立审计和实验协议。完整原生模型、逐条OOF、完整SHAP及100次抽样索引保留在工作目录outputs/beijing_optimization_20261117。',
              '图件文件的内部编号为生成脚本编号；Word按正文出现顺序另编号。所有论文图均由MATLAB实际绘制。']
    chemical=OUT/'chemical_interaction_sensitivity'
    values=pd.read_csv(chemical/'paired_difference_summary.csv')
    shapes=pd.read_csv(chemical/'supported_cell_shape_descriptors.csv')
    all_s=one(values,scope='all',group='all');shape=one(shapes,season='全部')
    summer=one(values,scope='regime',group='SUM-C1')
    lines += ['', '## RH与O3交互的信息集敏感性', '',
        f'同一115891条留出记录上，加入CO、NO2、SO2后，平均绝对交互由{all_s.reference_mean_abs:.3f}降至{all_s.chemical_mean_abs:.3f} μg/m³；{int(shape.supported_cells)}个有效分箱均值的Pearson相关为{shape.cell_Pearson:.3f}，分箱同号比例{100*shape.cell_sign_agreement:.1f}%。',
        f'总体有符号交互配对差为{all_s.difference_mean:+.3f} μg/m³，14日块95%区间[{all_s.difference_lo95:+.3f}, {all_s.difference_hi95:+.3f}]跨0；逐条差值的平均绝对值{all_s.mean_abs_difference:.3f} μg/m³。',
        f'夏季C1交互均值由{summer.reference_mean:+.3f}变为{summer.chemical_mean:+.3f} μg/m³。两条既定信息集路线各自选择参数，以上属于整条模型路线敏感性，不能解读为污染物的因果作用。']
    case=pd.read_csv(OUT/'cases/个例历史预测误差_共同有效站.csv')
    weather=one(case,Date='2015-07-12',context='CPM__weather__shared39')
    conditional=one(case,Date='2015-07-12',context='CPM__conditional_O3__shared39')
    lines += ['', '2015年7月12日32个共同有效站上，PM气象模型MAE'
        f'{weather.MAE:.3f}、平均偏差{weather.bias:+.3f} μg/m³；同日O3条件模型分别为'
        f'{conditional.MAE:.3f}、{conditional.bias:+.3f} μg/m³。该候选保留实际低估误差，日期未按模型成绩重选。']
    identity=OUT/'station_identity_sensitivity'
    identity_gains=pd.read_csv(identity/'paired_gain_CI.csv')
    lines += ['', '## 来源确证的站点编码路线对照', '',
        '仅合并官方编号及经纬度均一致的17对，70个时期标识变为53个。14个新模型沿用原uniform参数与训练测试行；39项其他输入不变。列数109变为92也改变列抽样路径，因此评价整条编码路线。']
    for target,label in [('CPM','PM2.5'),('CO3','O3')]:
        v=one(identity_gains,target=target,scope='all',group='all',block_days=14)
        lines.append(f'{label}相同{int(v.n):,}条测试记录，RMSE {v.RMSE_reference:.3f}→{v.RMSE_new:.3f}，差值{v.RMSE_gain:+.3f} [{v.RMSE_gain_lo95:+.3f}, {v.RMSE_gain_hi95:+.3f}] μg/m³。')
    lines += ['53编码未改善总体预测，70个时期标识的封存主实验保留；实际源映射、原生模型独立审核和完整负结果均另存。']
    path=OUT/'本轮模型实验_事实汇总.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return path

def main():
    for path in [OUT/'evaluation/independent_evaluation_complete.json',
                 OUT/'blocked_interpolation/evaluation/independent_evaluation_complete.json',
                 OUT/'secondary_controls/independent_audit.json',
                 OUT/'secondary_controls/paired_gain_CI_read_only_audit.json',
                 OUT/'chemical_interaction_sensitivity/independent_audit.json',
                 OUT/'figure_QA/final_figures_manifest.json',
                 OUT/'station_identity_sensitivity/independent_audit.json',
                 OUT/'station_identity_sensitivity/evaluation_complete.json',
                 OUT/'station_identity_sensitivity/evaluation_read_only_audit.json',
                 OUT/'retrospective_bootstrap/bootstrap_audit.json',
                 OUT/'retrospective_bootstrap/regime_thresholds/independent_audit.json',
                 OUT/'document_QA.json']:
        assert read(path)['status']=='passed',path
    document=OUT/'北京模型优化结果_历史验证与跨年对照.docx'
    assert document.exists() and sha(document)==read(OUT/'document_QA.json')['docx_sha256']
    assert sha(OUT/'secondary_controls/paired_gain_CI.csv')==read(OUT/'secondary_controls/paired_gain_CI_read_only_audit.json')['paired_gain_CI_sha256']
    fact_path=facts();files={}
    visual=read(OUT/'figure_QA/final_figures_manifest.json')
    approved_native={Path(p).resolve() for item in visual['all_figures'] for p in item['native_files'].values()}
    assert len(approved_native)==100
    def add(path,archive_name):
        path=Path(path)
        assert path.is_file(),path
        assert archive_name not in files,archive_name
        files[archive_name]=path
    folders=[(OUT/'figures','figures/forward'),(OUT/'retrospective_figures','figures/historical'),
             (OUT/'retrospective_bootstrap/figures','figures/threshold_global'),
             (OUT/'retrospective_bootstrap/regime_thresholds/figures','figures/threshold_regime'),
             (OUT/'legacy_figures_verified','figures/clustering_and_observed_case')]
    for folder,prefix in folders:
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ['.png','.pdf','.svg','.fig','.csv','.json','.txt']:continue
            if 'qa_previews' in path.relative_to(folder).parts:continue
            if path.suffix.lower() in ['.png','.pdf','.svg','.fig'] and path.resolve() not in approved_native:continue
            if '长沙' in path.name:continue
            add(path,prefix+'/'+path.relative_to(folder).as_posix())
    assert sum(p.suffix.lower() in ['.png','.pdf','.svg','.fig'] for p in files.values())==100
    for name in ['beijing_optimization_plot_v2.m','beijing_retrospective_plot_v3.m',
                 'beijing_retrospective_bootstrap_plot_v3.m','beijing_regime_thresholds_v3.m',
                 'beijing_regime_thresholds_paper_plot_v3.m',
                 'beijing_cluster_plot.m','beijing_case_fixed_threshold_plot.m',
                 'beijing_legacy_figure_display_v3.m']:
        add(ROOT/'analysis'/name,'MATLAB/'+name)
    add(ROOT/'analysis/beijing_render_all_paper_v3.m','MATLAB/beijing_render_all_paper_v3.m')
    legacy_names=['类别特征与占比.csv','逐站分季双高P75阈值.csv','聚类计算协议.json',
        '独立数值核查.json','聚类核验与结果.json','Kmeans_分季选择与稳定性.csv',
        'Kmeans_全部K候选.csv','Kmeans_日期块子抽样稳定性.csv',
        'Fig01_北京分季气象聚类雷达图_绘图数据.csv','Fig02_北京气象类别占比与分布_绘图数据.csv']
    for name in legacy_names:
        matches=list((OLD/'clustering').rglob(name));assert len(matches)==1,(name,matches)
        add(matches[0],'data/legacy_clustering/'+name)
    case_root=OLD/'cases/fixed_threshold_supplement'
    for name in ['固定阈值推荐候选_真实小时中位数四分位数_作图CSV.csv',
        '固定阈值WRF-Chem候选模拟清单_BJT与UTC.csv','固定阈值_独立复算核验.json',
        '固定阈值推荐候选_全部站点从小时重算日浓度与资格核验.csv',
        '补充固定阈值实验_定义与观测排序规则.json']:
        add(case_root/name,'data/legacy_observed_case/'+name)
    for name,path in list(files.items()):
        if path.suffix.lower()=='.png':
            for extension in ['.pdf','.svg','.fig']:
                assert path.with_suffix(extension).exists(),(name,extension)
    for folder,label in [(OUT/'evaluation','data/forward_evaluation'),
                         (OUT/'blocked_interpolation/evaluation','data/historical_evaluation'),
                         (OUT/'secondary_controls','data/matched_controls')]:
        for name in ['metrics_all_groups.csv','paired_gain_CI.csv','route_catalog.csv',
                     'matched_controls_metrics.csv','independent_evaluation_complete.json','independent_audit.json',
                     'paired_gain_CI_read_only_audit.json','measurement_policy_period_metrics.csv',
                     'forward_figure_CI_independent_audit.json','document_input_readonly_audit.json']:
            if (folder/name).exists():add(folder/name,label+'/'+name)
    for folder,label in [(OUT/'modeling','protocols/forward'),(OUT/'blocked_interpolation','protocols/historical'),
                         (OUT/'retrospective_bootstrap','data/bootstrap'),
                         (OUT/'retrospective_bootstrap/regime_thresholds','data/regime_thresholds')]:
        for name in ['protocol.json','full_fit_selection.json','thresholds.csv','main_effect_curves.csv',
                     'regime_reference_support.csv','RH_forest_plot_data.csv','O3_forest_plot_data.csv',
                     'root_matching_all_draws.csv','root_draw_diagnostics.csv','bootstrap_audit.json',
                     'selection_adapter_audit.json','independent_audit.json','registration.json',
                     'resolved_input_protocol.json','audit_precision_amendment_v4.json',
                     'complete.json','bootstrap_complete.json','static_QA.json',
                     'launch_status.json','pipeline_recovery_v4.json',
                     'independent_audit_combinations.csv','combination_status.csv',
                     'resolution_all_baseline_roots.csv','root_anchor_sensitivity_complete.csv']:
            if (folder/name).exists():add(folder/name,label+'/'+name)
    for path in (OUT/'cases').glob('*.csv'):add(path,'data/cases/'+path.name)
    identity=OUT/'station_identity_sensitivity'
    for path in identity.rglob('*'):
        if path.is_file() and path.suffix.lower() in ['.csv','.json']:
            add(path,'data/station_identity_sensitivity/'+path.relative_to(identity).as_posix())
    for name in ['final_figures_manifest.json','最终论文图核查记录.md']:
        add(OUT/'figure_QA'/name,'verification/'+name)
    add(ROOT/'analysis/beijing_finalize_figure_review_v3.py','verification/beijing_finalize_figure_review_v3.py')
    for path in (OUT/'retrospective_bootstrap/global_resolution_diagnostics').iterdir():
        if path.is_file() and path.suffix.lower() in ['.csv','.json']:
            add(path,'data/global_threshold_resolution/'+path.name)
    chemical=OUT/'chemical_interaction_sensitivity'
    for path in chemical.rglob('*'):
        if path.is_file() and path.suffix.lower() in ['.csv','.json']:
            add(path,'data/chemical_interaction_sensitivity/'+path.relative_to(chemical).as_posix())
    for path in (OUT/'retrospective_explanations/attribution_sampling_stability').glob('*.csv'):
        add(path,'data/class_attribution_stability/'+path.name)
    sensitivity=OUT/'blocked_interpolation/evaluation/attribution_design_sensitivity'
    for path in sensitivity.iterdir():
        if path.is_file():add(path,'data/attribution_design_sensitivity/'+path.name)
    add(fact_path,'实验事实汇总.md')
    index=io.StringIO();writer=csv.writer(index);writer.writerow(['archive_path','bytes','sha256'])
    for name,path in sorted(files.items()):writer.writerow([name,path.stat().st_size,sha(path)])
    with ZipFile(DEST,'w',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in sorted(files.items()):archive.write(path,name)
        archive.writestr('SHA256SUMS.csv',index.getvalue().encode('utf-8-sig'))
        archive.writestr('README.txt',('先阅读实验事实汇总.md。PNG用于查看，PDF和SVG为矢量输出，FIG为可编辑MATLAB源图。\n'
            'MATLAB脚本根目录指向本机原实验目录；在其他电脑运行时修改脚本中的root路径并保留对应CSV。\n'
            '模型成绩、信息集差异、匹配阈值规则及未检出结果均在数据表中保留。\n'
            '本包不包含体积较大的原生模型或完整逐条SHAP；这些文件原位保留在本机实验目录。\n').encode('utf-8'))
    with ZipFile(DEST) as archive:assert archive.testzip() is None
    (OUT/'figure_package_QA.json').write_text(json.dumps({'status':'passed','files':len(files)+2,
        'bytes':DEST.stat().st_size,'zip_crc_test':'passed','sha256':sha(DEST),
        'producer_sha256':sha(__file__)},ensure_ascii=False,indent=2),encoding='utf-8')
    print(DEST)

if __name__=='__main__':main()
