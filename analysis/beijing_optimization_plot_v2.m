function beijing_optimization_plot_v2(which)
% Real diagnostic and frozen-route evaluation figures. No model is trained.
% Keep this function idle while training is using RAM/GPU; run after release.
% Examples: beijing_optimization_plot_v2('diagnostic');
%           beijing_optimization_plot_v2('performance');
% Default 'all' draws the diagnostic and every evaluation file actually ready.
% 'shap' draws exact-OOF class contribution and summary files once available.
if nargin<1,which="all";end
which=string(which);
root='E:/2026论文3/outputs/beijing_optimization_20261117';
out=fullfile(root,'figures');if ~isfolder(out),mkdir(out);end
plotData=fullfile(out,'plot_data');if ~isfolder(plotData),mkdir(plotData);end
captions=strings(0,1);

if ismember(which,["all","diagnostic"])
    a=readCsv(fullfile(root,'diagnostics','分研究年_PM观测分布.csv'));
    b=readCsv(fullfile(root,'diagnostics','训练与外层测试分布漂移_完整分季.csv'));
    a=sortrows(a,'research_year');b=sortrows(b(b.season=="全部",:),'research_year');
    assert(isequal(a.research_year(:)',2015:2024));
    assert(isequal(b.research_year(:)',2018:2024));
    [matched,where]=ismember(b.research_year,a.research_year);assert(all(matched));
    assert(all(a.n(where)==b.n_test));
    assert(max(abs(a.mean_PM(where)-b.test_mean))<1e-6);
    assert(max(abs(b.xgb_pred_mean-b.test_mean-b.xgb_bias))<1e-6);
    nObs=sum(a.n);nOOF=sum(b.n_test);
    assert(nObs==118344 && nOOF==84367);
    f=paper(17,10.6);
    ax=axisStyle(f,[.11 .53 .85 .38]);hold(ax,'on');
    h1=plot(ax,a.research_year,a.mean_PM,'-o','Color',[.12 .15 .18],...
        'MarkerFaceColor','white','MarkerSize',4,'LineWidth',1.1);
    h2=plot(ax,b.research_year,b.xgb_pred_mean,'--s','Color',[.65 .23 .16],...
        'MarkerFaceColor','white','MarkerSize',4,'LineWidth',1.1);
    set(ax,'XLim',[2014.65 2024.35],'XTick',2015:2024,'XTickLabel',[],'YLim',[0 100],'YTick',0:20:100);
    ylabel(ax,'PM_{2.5} / (\mu g\cdot m^{-3})','Interpreter','tex','FontName','Times New Roman','FontSize',8.5);
    title(ax,'(a) 研究年平均浓度','FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
    legend(ax,[h1 h2],{sprintf('实测站点日均值（n = %s）',commas(nObs)),...
        sprintf('原时间外预测均值（n = %s）',commas(nOOF))},...
        'Location','northeast','FontName','宋体','FontSize',8,'Box','off','Interpreter','none');
    ax=axisStyle(f,[.11 .145 .85 .285]);hold(ax,'on');
    bar(ax,b.research_year,b.xgb_bias,.57,'FaceColor',[.22 .42 .56],'EdgeColor','none');
    yline(ax,0,'Color',[.28 .30 .32],'LineWidth',.6);
    maxBias=5*ceil(max(b.xgb_bias)/5);minBias=5*floor(min([b.xgb_bias;0])/5);
    ylim(ax,[minBias-2 maxBias+5]);
    for k=1:height(b)
        text(ax,b.research_year(k),b.xgb_bias(k)+.9,sprintf('%+.1f',b.xgb_bias(k)),...
            'HorizontalAlignment','center','FontName','Times New Roman','FontSize',8);
    end
    set(ax,'XLim',[2014.65 2024.35],'XTick',2015:2024);
    ylabel(ax,'预测偏差 / (\mu g\cdot m^{-3})','Interpreter','tex','FontName','宋体','FontSize',8.5);
    xlabel(ax,'研究年（3月至次年2月）','FontName','宋体','FontSize',8.5,'Interpreter','none');
    title(ax,'(b) 原时间外预测偏差','FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
    stem='Fig01_北京PM跨年浓度变化与原模型偏差';savePaper(f,out,stem);
    writetable(a,fullfile(plotData,[stem '_实测.csv']),'Encoding','UTF-8');
    writetable(b,fullfile(plotData,[stem '_原OOF.csv']),'Encoding','UTF-8');
    captions(end+1)="图1 北京PM2.5研究年实测均值、原纯XGBoost时间外预测均值及偏差。研究年自3月至次年2月；实测均值由全部有效站点日统计，原模型仅2018—2024年有OOF。偏差为预测减实测，未用测试年均值校正预测。实测n=118344、OOF n=84367；逐年n保存在配套作图表。";
end

metricsFile=fullfile(root,'evaluation','metrics_all_groups.csv');
if ismember(which,["all","performance"]) && isfile(metricsFile)
    m=readCsv(metricsFile);
    mainCohort="all_route_valid_OOF";pairedCohort="paired_PM_O3_82991";
    ids=["old_CPU::CPM__weather::xgb_global",...
        "new_CUDA::CPM__weather__shared39::uniform",...
        "new_CUDA::CPM__weather__shared39::time_weighted",...
        "new_CUDA::CPM__weather__shared39::selected",...
        "new_CUDA::CPM__weather__four_season_models::selected",...
        "new_CUDA::CPM__weather__physics47::selected",...
        "new_CUDA::CPM__weather__recent3_ablation::selected"];
    names=["原等权基准（CPU）","39项 等权（CUDA）","39项 时间加权",...
        "39项 内层选择","39项 真分季","47项 物理增强","39项 近期3年消融"];
    colors=[.22 .24 .27;.18 .36 .52;.13 .43 .64;.04 .27 .43;...
        .66 .31 .13;.13 .43 .31;.45 .27 .56];
    markers={'o','o','s','d','^','d','o'};
    main=selectRows(m,ids,mainCohort);
    assert(all(main.n==84367),'Main PM comparison must keep the full identical natural-target OOF cohort.');
    assert(all(isfinite(main.RMSE)&main.RMSE>=0)&all(isfinite(main.R2)));
    chemicalIds=["old_CPU::CPM__conditional_O3::xgb_global",...
        "new_CUDA::CPM__weather__shared39::selected",...
        "new_CUDA::CPM__conditional_O3__shared39::selected",...
        "new_CUDA::CPM__chemical_controls::selected",...
        "new_CUDA::CPM__chemical_plus_O3::selected"];
    chemicalNames=["原气象＋O_3（CPU）","39项 气象","39项 气象＋O_3",...
        "39项 气象＋3气体","39项 气象＋3气体＋O_3"];
    chemical=selectRows(m,chemicalIds,pairedCohort);
    assert(all(chemical.n==82991),'Chemical comparison must use the exact common PM/O3 keys, including missing gases.');
    f=paper(17,15.5);
    a=axisStyle(f,[.315 .585 .29 .33]);hold(a,'on');
    for k=1:height(main)
        face=colors(k,:);if k==height(main),face='white';end
        plot(a,main.RMSE(k),k,'LineStyle','none','Marker',markers{k},'MarkerSize',5.3,...
            'MarkerEdgeColor',colors(k,:),'MarkerFaceColor',face,'LineWidth',1);
        text(a,main.RMSE(k)+.9,k,sprintf('%.2f',main.RMSE(k)),...
            'FontName','Times New Roman','FontSize',8,'VerticalAlignment','middle');
    end
    set(a,'YDir','reverse','YTick',1:height(main),'YTickLabel',names,'YLim',[.4 height(main)+.6],...
        'FontName','宋体','FontSize',8,'XLim',[0 5*ceil((max(main.RMSE)+4)/5)]);
    xlabel(a,'RMSE / (\mu g\cdot m^{-3})','FontName','Times New Roman','Interpreter','tex','FontSize',8.5);
    title(a,sprintf('(a) 气象路线（n = %s）',commas(main.n(1))),...
        'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
    a=axisStyle(f,[.715 .585 .23 .33]);hold(a,'on');
    for k=1:height(main)
        face=colors(k,:);if k==height(main),face='white';end
        plot(a,main.R2(k),k,'LineStyle','none','Marker',markers{k},'MarkerSize',5.3,...
            'MarkerEdgeColor',colors(k,:),'MarkerFaceColor',face,'LineWidth',1);
        text(a,main.R2(k)+.035,k,sprintf('%.3f',main.R2(k)),...
            'FontName','Times New Roman','FontSize',8,'VerticalAlignment','middle');
    end
    set(a,'YDir','reverse','YTick',[],'YLim',[.4 height(main)+.6],...
        'XLim',[min(0,.1*floor(min(main.R2)/.1)) 1]);
    xline(a,0,':','Color',[.5 .5 .5],'LineWidth',.55);
    xlabel(a,'R^2','FontName','Times New Roman','Interpreter','tex','FontSize',8.5);
    title(a,'(b) 同一气象路线','FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
    a=axisStyle(f,[.315 .14 .63 .32]);hold(a,'on');
    chemColors=[.35 .36 .38;.04 .27 .43;.19 .48 .67;.58 .28 .48;.72 .35 .16];
    for k=1:height(chemical)
        plot(a,chemical.RMSE(k),k,'o','MarkerSize',5.3,'MarkerFaceColor',chemColors(k,:),...
            'MarkerEdgeColor',chemColors(k,:),'LineStyle','none');
        text(a,chemical.RMSE(k)+.45,k,sprintf('%.2f',chemical.RMSE(k)),...
            'FontName','Times New Roman','FontSize',8,'VerticalAlignment','middle');
    end
    set(a,'YDir','reverse','YTick',1:height(chemical),'YTickLabel',chemicalNames,...
        'YLim',[.4 height(chemical)+.6],'FontName','宋体','FontSize',8,'TickLabelInterpreter','tex',...
        'XLim',[0 5*ceil((max(chemical.RMSE)+2)/5)]);
    xlabel(a,'RMSE / (\mu g\cdot m^{-3})','FontName','Times New Roman','Interpreter','tex','FontSize',8.5);
    title(a,sprintf('(c) 化学协变量敏感性（共同键 n = %s）',commas(chemical.n(1))),...
        'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
    stem='Fig02_北京预定优化路线的真实时间外性能';savePaper(f,out,stem);
    writetable(main,fullfile(plotData,[stem '_气象路线.csv']),'Encoding','UTF-8');
    writetable(chemical,fullfile(plotData,[stem '_化学敏感性.csv']),'Encoding','UTF-8');
    captions(end+1)="图2 北京PM2.5各预定优化路线在相同时间外样本上的表现。上两面板天气路线均n=84367；39及47指非站点输入数，另含站名版本指示列。近期3年为独立消融；四个真分季模型合计覆盖全部历史有效记录，其他全季可采用路线以正权重保留全部历史记录。下方面板严格使用82991条相同PM/O3有效键，3气体为CO、NO2、SO2；气体缺测由原生缺失分支处理，不据完整气体样本删除后报告主分。点为完整OOF误差统计，非置信区间。路线按事先列定顺序，不按外层得分排序。";
    % A concise seasonal check exposes a pooled-score gain that hides summer.
    plotSeasonalPerformance(m,ids,names,mainCohort,out,plotData);
    captions(end+1)="图S1 原等权基准及预定优化天气路线的分季时间外R2。列为春夏秋冬，行与图2相同。各季完整自然目标有效OOF均参与评分。颜色以0为中点；单元格同时给出实际R2，负值表示误差大于同季观测均值参照。";
else
    if ismember(which,["all","performance"])
        fprintf('No performance figure drawn: actual evaluation metrics CSV is not ready.\n');
    end
end

gainFile=fullfile(root,'evaluation','paired_gain_CI.csv');
if ismember(which,["all","performance"]) && isfile(gainFile)
    gain=readCsv(gainFile);
    plotPairedGain(gain,out,plotData);
    captions(end+1)="图S2 配对日期块重抽样的RMSE改善及95%区间。横轴是图示各行参考RMSE减新路线RMSE，正值表示误差降低，虚线为0；各行明确采用原CPU、新CUDA等权或half2作为对应参照。区间为固定OOF预测的2000次14日整日期块配对重抽样；7/28日敏感性另存正式全表。标题列出共同样本数，逐行配对路线与样本数在作图数据中给出。";
end
classFile=fullfile(root,'explanations','各气象类别内贡献_完整与共同队列.csv');
if ismember(which,["all","shap"]) && isfile(classFile)
    classes=readCsv(classFile);
    plotClassContributions(classes,"shared39",out,plotData);
    plotClassContributions(classes,"physics47",out,plotData);
    plotTotalComposition(classes,out,plotData);
    captions(end+1)="图3 优化39项基础路线在同一气象类别内的相对气象贡献。PM2.5与O3均使用82991条共同有效OOF记录；C1/C2沿用原分季纯物理K-means标签，没有重聚类。分母为各模型完整气象组的平均绝对分组SHAP之和，排除站点和时间控制及化学组。图示为各类前三名并集，数字标示类内前三、黑框为第一；图示项目列和不要求100%。";
    captions(end+1)="图S3 47项物理增强路线的类别内相对气象贡献。队列、类别及标示规则与图3相同；夜间BLH、标量风、日最高温等与原同物理组的有符号SHAP先合并，再取绝对值平均。风矢量一致性及露点为新增物理组；分母使用该模型完整气象组，不假定仍为21组。";
    captions(end+1)="图5 PM2.5模型在相同82991条共同有效OOF记录上，气象、化学及时间站点控制变量占总归因的组成。各预定义组先求完整OOF平均绝对SHAP，再按kind累加；分母为全部分组平均绝对SHAP之和，不是模型R2或污染浓度。依据原始类内mean_abs_SHAP按各类n加权恢复共同队列的组重要性。O3、CO、NO2、SO2均归化学组，不并入气象；时间与站点控制单列。";
end
drawFile=fullfile(root,'explanations','SHAP摘要绘图_完整OOF排名与颜色分位.csv');
rankFile=fullfile(root,'explanations','全OOF总体与分季贡献.csv');
if ismember(which,["all","shap"]) && isfile(drawFile) && isfile(rankFile)
    draws=readCsv(drawFile);ranks=readCsv(rankFile);
    plotShapSummary(draws,ranks,"shared39",out,plotData);
    plotShapSummary(draws,ranks,"physics47",out,plotData);
    captions(end+1)="图4 优化39项基础纯XGBoost的双目标SHAP摘要。排序及平均绝对贡献由完整OOF计算，散点为预定研究年×季节抽样且每变量最多1400点，仅用于展示；颜色为完整OOF中该变量取值的平均秩经验分位数，风向圆周组以灰色表示，不用线性高低色表达。正负SHAP相对于各折训练模型基准。";
    captions(end+1)="图S4 47项物理增强纯XGBoost的双目标SHAP摘要。分组与图S3一致，代表取值字段使用源CSV显式列报；日与夜间或均值与最大值共同入组时，不能把颜色当作组内全部输入的唯一取值。完整OOF用于统计，抽样仅用于散点展示。";
end
if ~isempty(captions)
    file=fullfile(out,['图注_' char(which) '.txt']);
    fid=fopen(file,'w','n','UTF-8');assert(fid>=0);cleanup=onCleanup(@()fclose(fid));
    for k=1:numel(captions),fprintf(fid,'%s\n\n',captions(k));end
    clear cleanup;
end
end

function plotClassContributions(c,block,out,plotData)
targets=["CPM","CO3"];
contexts=""+targets+"__weather__"+block;
z=c(ismember(c.context,contexts)&c.cohort=="paired_targets"&c.kind=="weather",:);
if isempty(z)
    fprintf('No class figure drawn: actual %s SHAP rows are not ready.\n',block);return;
end
codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
names=["春C1","春C2","夏C1","夏C2","秋C1","秋C2","冬C1","冬C2"];
features=unique(z.feature_group(z.weather_rank<=3),'stable');
preferred=["相对湿度","边界层高度","前期边界层高度","前期降水","前期七日降水",...
    "海平面气压","近地面风速","近地面风向","风矢量一致性","高空风速","高空风向",...
    "气温","前期气温","太阳辐射","前期太阳辐射","前期七日太阳辐射",...
    "温湿耦合代理","通风耦合代理","露点温度","前期相对湿度","总云量","降水","前期近地面风速"];
features=[preferred(ismember(preferred,features)),features(~ismember(features,preferred))'];
features=features(:)';assert(~isempty(features));
f=paper(17,min(23,max(13.8,4+.84*numel(features))));
top=5*ceil(max(z.contribution_pct_weather)/5);top=max(top,45);
counts=table();
for t=1:2
    part=z(z.target==targets(t),:);values=nan(numel(features),8);ranks=values;
    subtotal=0;
    for j=1:8
        cellrows=part(part.Regime_code==codes(j),:);
        assert(~isempty(cellrows) && abs(sum(cellrows.contribution_pct_weather)-100)<1e-5);
        if block=="shared39",assert(height(cellrows)==21,'Main shared39 weather denominator must be21 groups.');end
        assert(numel(unique(cellrows.n))==1);
        subtotal=subtotal+cellrows.n(1);
        sample=cellrows(1,{'context','target','cohort','Regime_code','n','n_dates'});
        sample.n_weather_groups=height(cellrows);
        if isempty(counts),counts=sample;else,counts=[counts;sample];end %#ok<AGROW>
        for i=1:numel(features)
            row=cellrows(cellrows.feature_group==features(i),:);assert(height(row)==1);
            values(i,j)=row.contribution_pct_weather;ranks(i,j)=row.weather_rank;
        end
    end
    assert(subtotal==82991,'Class contribution primary plots require common82991 keys.');
    ax=axisStyle(f,[.24 .555-(t-1)*.455 .62 .365]);imagesc(ax,values);hold(ax,'on');
    clim(ax,[0 top]);colormap(ax,parula(256));
    set(ax,'XTick',1:8,'XTickLabel',names,'YTick',1:numel(features),'YTickLabel',features,...
        'FontName','宋体','FontSize',8,'TickLength',[0 0],'TickLabelInterpreter','none');
    for i=1:numel(features)
        for j=1:8
            if ranks(i,j)<=3
                ink=[1 1 1];if values(i,j)>.69*top,ink=[.05 .05 .05];end
                text(ax,j,i,sprintf('%.1f',values(i,j)),'HorizontalAlignment','center',...
                    'FontName','Times New Roman','FontSize',8,'Color',ink);
                if ranks(i,j)==1,rectangle(ax,'Position',[j-.48 i-.48 .96 .96],...
                    'EdgeColor','k','LineWidth',1.05);end
            end
        end
    end
    for boundary=[2.5 4.5 6.5],xline(ax,boundary,'w-','LineWidth',1.3);end
    if t==1,label='(a) PM_{2.5}';else,label='(b) O_3 MDA8';end
    title(ax,label,'FontName','Times New Roman','Interpreter','tex','FontSize',9,'FontWeight','normal');
end
b=colorbar(ax,'Position',[.89 .16 .015 .68]);b.Label.String='气象组内相对贡献 / %';
b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='none';
b.Label.Units='normalized';b.Label.Position=[4.3 .5 0];
if block=="shared39",stem='Fig03_优化39项模型各气象类别内贡献';
else,stem='FigS3_物理增强模型各气象类别内贡献';end
savePaper(f,out,stem);
writetable(z,fullfile(plotData,[stem '_完整气象组.csv']),'Encoding','UTF-8');
writetable(counts,fullfile(plotData,[stem '_各类样本数.csv']),'Encoding','UTF-8');
end

function plotShapSummary(d,r,block,out,plotData)
targets=["CPM","CO3"];contexts=""+targets+"__weather__"+block;
d=d(ismember(d.context,contexts)&d.kind=="weather",:);
r=r(ismember(r.context,contexts)&r.kind=="weather"&r.scope=="all",:);
if isempty(d) || isempty(r)
    fprintf('No summary figure drawn: actual %s SHAP rows are not ready.\n',block);return;
end
f=paper(17,12.8);
for t=1:2
    z=d(d.target==targets(t),:);ordering=sortrows(r(r.target==targets(t),:),'mean_abs_SHAP','descend');
    ordering=ordering(1:min(14,height(ordering)),:);
    a=axisStyle(f,[.225+(t-1)*.48 .17 .25 .73]);hold(a,'on');rng(20261116);
    for k=1:height(ordering)
        p=z(z.feature_group==ordering.feature_group(k),:);assert(~isempty(p));
        if height(p)>1400,p=p(sort(randperm(height(p),1400)),:);end
        value=p.SHAP;jitter=swarm(value);color=p.color_percentile_full_OOF;
        valid=isfinite(color);
        if any(valid)
            scatter(a,value(valid),k+jitter(valid),3,color(valid),'filled');
        end
        if any(~valid),scatter(a,value(~valid),k+jitter(~valid),3,[.46 .48 .51],'filled');end
    end
    xline(a,0,'Color',[.35 .35 .35],'LineWidth',.6);
    set(a,'YDir','reverse','YTick',1:height(ordering),'YTickLabel',ordering.feature_group,...
        'YLim',[.3 height(ordering)+.7],'FontName','宋体','FontSize',7.7,'TickLabelInterpreter','none');
    xlabel(a,'SHAP贡献 / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8.2);
    colormap(a,diverging(256));clim(a,[0 1]);
    if t==1,label='(a) PM_{2.5}';else,label='(b) O_3 MDA8';end
    title(a,sprintf('%s  n = %s',label,commas(ordering.n(1))),...
        'FontName','Times New Roman','Interpreter','tex','FontSize',9,'FontWeight','normal');
end
a=axes(f,'Position',[.37 .027 .28 .01],'Visible','off');colormap(a,diverging(256));clim(a,[0 1]);
b=colorbar(a,'southoutside','Position',[.37 .035 .28 .008]);
b.Ticks=[0 1];b.TickLabels={'低','高'};b.FontName='宋体';b.FontSize=7.5;
b.Label.String='变量在完整OOF中的取值分位数';b.Label.FontName='宋体';b.Label.FontSize=7.5;b.Label.Interpreter='none';
if block=="shared39",stem='Fig04_优化39项模型双目标SHAP摘要';
else,stem='FigS4_物理增强模型双目标SHAP摘要';end
savePaper(f,out,stem);
writetable(d,fullfile(plotData,[stem '_显示抽样.csv']),'Encoding','UTF-8');
writetable(r,fullfile(plotData,[stem '_完整OOF气象排名.csv']),'Encoding','UTF-8');
end

function j=swarm(v)
edges=linspace(min(v)-1e-8,max(v)+1e-8,81);bins=discretize(v,edges);
j=zeros(size(v));counts=accumarray(bins,1,[80 1]);mx=max(counts);
for k=1:80
    ids=find(bins==k);n=numel(ids);if n==0,continue,end
    ids=ids(randperm(n));j(ids)=linspace(-.35,.35,n)*(n/mx)^.5;
end
end

function plotTotalComposition(c,out,plotData)
contexts=["CPM__weather__shared39","CPM__conditional_O3__shared39",...
    "CPM__chemical_controls","CPM__chemical_plus_O3"];
names=["39项 气象","39项 气象＋O_3","39项 气象＋3气体","39项 气象＋3气体＋O_3"];
kinds=["weather","chemical","control"];labels=["气象组","化学组","时间与站点控制组"];
shares=zeros(numel(contexts),3);groupRows=table();
for r=1:numel(contexts)
    p=c(c.context==contexts(r)&c.target=="CPM"&c.cohort=="paired_targets",:);
    if isempty(p)
        fprintf('No total-composition figure drawn: exact %s group rows are not ready.\n',contexts(r));return;
    end
    groups=unique(p.feature_group,'stable');a=zeros(numel(groups),1);kind=strings(numel(groups),1);
    for g=1:numel(groups)
        q=p(p.feature_group==groups(g),:);
        assert(height(q)==8 && numel(unique(q.Regime_code))==8 && sum(q.n)==82991);
        assert(numel(unique(q.kind))==1 && ismember(q.kind(1),kinds));
        a(g)=sum(q.n.*q.mean_abs_SHAP)/sum(q.n);kind(g)=q.kind(1);
    end
    denominator=sum(a);assert(denominator>0 && all(isfinite(a)));
    for j=1:3,shares(r,j)=100*sum(a(kind==kinds(j)))/denominator;end
    piece=table(repmat(contexts(r),numel(groups),1),groups,kind,a,100*a/denominator,...
        repmat(82991,numel(groups),1),'VariableNames',...
        {'context','feature_group','kind','mean_abs_SHAP_common','contribution_pct_all_common','n'});
    if isempty(groupRows),groupRows=piece;else,groupRows=[groupRows;piece];end %#ok<AGROW>
end
assert(max(abs(sum(shares,2)-100))<1e-8);
f=paper(17,7.6);ax=axisStyle(f,[.31 .23 .64 .66]);hold(ax,'on');
h=barh(ax,1:numel(contexts),shares,.6,'stacked');
palette=[.12 .36 .54;.65 .30 .15;.32 .34 .37];
for j=1:3,h(j).FaceColor=palette(j,:);h(j).EdgeColor='none';end
for r=1:numel(contexts)
    left=0;
    for j=1:3
        if shares(r,j)>=6
            text(ax,left+shares(r,j)/2,r,sprintf('%.1f',shares(r,j)),...
                'HorizontalAlignment','center','VerticalAlignment','middle',...
                'Color','white','FontName','Times New Roman','FontSize',8.5);
        end
        left=left+shares(r,j);
    end
end
set(ax,'YDir','reverse','YTick',1:numel(contexts),'YTickLabel',names,...
    'TickLabelInterpreter','tex','FontName','宋体','FontSize',8,...
    'XLim',[0 100],'XTick',0:25:100,'YLim',[.4 numel(contexts)+.6]);
xlabel(ax,'总归因组成 / %','FontName','宋体','FontSize',8.5,'Interpreter','none');
title(ax,'PM_{2.5} 共同OOF队列 n = 82,991','FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','tex');
legend(ax,h,labels,'FontName','宋体','FontSize',8,'Box','off',...
    'Orientation','horizontal','Location','southoutside','Interpreter','none');
stem='Fig05_气象化学与控制变量的总归因组成';savePaper(f,out,stem);
writetable(groupRows,fullfile(plotData,[stem '_完整分组.csv']),'Encoding','UTF-8');
summary=table(contexts',shares(:,1),shares(:,2),shares(:,3),repmat(82991,numel(contexts),1),...
    'VariableNames',{'context','weather_pct','chemical_pct','control_pct','n'});
writetable(summary,fullfile(plotData,[stem '_三类总组成.csv']),'Encoding','UTF-8');
end

function plotSeasonalPerformance(m,ids,names,cohort,out,plotData)
seasons=["春季","夏季","秋季","冬季"];
v=nan(numel(ids),4);n=v;records=m([],:);
for k=1:numel(ids)
    for s=1:4
        row=m(m.route_id==ids(k)&m.target=="CPM"&m.cohort==cohort&...
            m.scope=="season"&m.group==seasons(s),:);
        assert(height(row)==1,'A seasonal metric row is missing or duplicated.');
        v(k,s)=row.R2;n(k,s)=row.n;records=[records;row]; %#ok<AGROW>
    end
end
assert(all(isfinite(v),'all'));
f=paper(17,9.2);a=axisStyle(f,[.315 .16 .56 .74]);
imagesc(a,v);hold(a,'on');set(a,'YTick',1:numel(ids),'YTickLabel',names,...
    'XTick',1:4,'XTickLabel',seasons,'FontName','宋体','FontSize',8,'TickLength',[0 0]);
span=max(.5,.1*ceil(max(abs(v),[],'all')/.1));clim(a,[-span span]);colormap(a,diverging(257));
for k=1:size(v,1)
    for s=1:4
        ink=[.1 .1 .1];if abs(v(k,s))>.65*span,ink=[1 1 1];end
        text(a,s,k,sprintf('%.3f',v(k,s)),'FontName','Times New Roman','FontSize',8.5,...
            'Color',ink,'HorizontalAlignment','center');
    end
end
b=colorbar(a,'Position',[.90 .21 .015 .64]);b.Label.String='时间外 R^2';
b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
b.Label.Units='normalized';b.Label.Position=[3.5 .5 0];
title(a,'分季模型表现','FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
stem='FigS1_北京优化路线分季R2';savePaper(f,out,stem);
writetable(records,fullfile(plotData,[stem '.csv']),'Encoding','UTF-8');
end

function plotPairedGain(gain,out,plotData)
% Exact pairs are selected by route strings, not contrast labels or scores.
old="old_CPU::CPM__weather::xgb_global";
uniform="new_CUDA::CPM__weather__shared39::uniform";
half2="new_CUDA::CPM__weather__shared39::half2";
ids=["new_CUDA::CPM__weather__shared39::uniform",...
    "new_CUDA::CPM__weather__shared39::time_weighted",...
    "new_CUDA::CPM__weather__shared39::selected",...
    "new_CUDA::CPM__weather__four_season_models::selected",...
    "new_CUDA::CPM__weather__physics47::selected",...
    "new_CUDA::CPM__weather__recent3_ablation::selected"];
references=[old,uniform,uniform,half2,half2,uniform];
names=["等权CUDA 相对原CPU","时间加权 相对新等权","内层选择 相对新等权",...
    "真分季 相对half2","47项增强 相对half2","近期3年 相对新等权"];
selected=gain([],:);
for k=1:numel(ids)
    z=gain(gain.reference_route==references(k)&gain.new_route==ids(k)&gain.target=="CPM"&...
        gain.scope=="all"&gain.group=="all"&gain.block_days==14&gain.cohort=="all_route_valid_OOF",:);
    % The primary weather comparison uses full84367 paired keys, not the
    % separately reported common-ozone or gas-complete subsets.
    z=z(z.n==84367,:);
    assert(height(z)==1,'Expected exactly one full-cohort paired gain row.');
    selected=[selected;z]; %#ok<AGROW>
end
f=paper(17,8);a=axisStyle(f,[.315 .20 .62 .69]);hold(a,'on');
colors=[.18 .36 .52;.13 .43 .64;.04 .27 .43;.66 .31 .13;.13 .43 .31;.45 .27 .56];
for k=1:height(selected)
    plot(a,[selected.RMSE_gain_lo95(k) selected.RMSE_gain_hi95(k)],[k k],'-','Color',colors(k,:),'LineWidth',1.2);
    plot(a,selected.RMSE_gain(k),k,'o','MarkerFaceColor',colors(k,:),...
        'MarkerEdgeColor',colors(k,:),'MarkerSize',5,'LineWidth',.8);
end
xline(a,0,'k:','LineWidth',.65);
set(a,'YDir','reverse','YTick',1:numel(ids),'YTickLabel',names,'YLim',[.4 numel(ids)+.6],...
    'FontName','宋体','FontSize',8);
xlabel(a,'参考路线RMSE - 新路线RMSE / (\mu g\cdot m^{-3})',...
    'FontName','宋体','Interpreter','tex','FontSize',8.5);
title(a,sprintf('共同键 n = %s，14日块95%%区间',commas(selected.n(1))),...
    'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
stem='FigS2_北京优化路线配对误差改善与95区间';savePaper(f,out,stem);
writetable(selected,fullfile(plotData,[stem '.csv']),'Encoding','UTF-8');
end

function selected=selectRows(m,ids,cohort)
selected=m([],:);
for k=1:numel(ids)
    z=m(m.route_id==ids(k)&m.target=="CPM"&m.scope=="all"&m.group=="all"&m.cohort==cohort,:);
    assert(height(z)==1,'A frozen performance row is missing or duplicated: %s',ids(k));
    selected=[selected;z]; %#ok<AGROW>
end
end
function t=readCsv(p)
opts=detectImportOptions(p,'Encoding','UTF-8','VariableNamingRule','preserve');
names=["context","target","spec","strategy","information_set","scope","group","cohort","family",...
    "origin","route_id","reference_route","new_route","contrast","season","Regime_code",...
    "feature_group","kind","feature","representative"];
opts=setvartype(opts,intersect(string(opts.VariableNames),names,'stable'),'string');
t=readtable(p,opts);
end
function f=paper(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h],'Renderer','painters');
set(f,'PaperUnits','centimeters','PaperSize',[w h],'PaperPosition',[0 0 w h],...
    'PaperPositionMode','manual','InvertHardcopy','off');
end
function a=axisStyle(f,position)
a=axes(f,'Position',position,'Box','off','FontName','Times New Roman','FontSize',8,...
    'LineWidth',.6,'TickDir','out','TickLength',[.014 .014]);
end
function c=diverging(n)
anchors=[34 79 124;119 169 205;248 247 241;224 133 95;158 36 43]/255;
c=interp1(linspace(0,1,5),anchors,linspace(0,1,n));
end
function savePaper(f,out,stem)
drawnow;name=fullfile(out,stem);
bars=findobj(f,'Type','ColorBar');
for b=bars'
    if b.Position(4)>b.Position(3)
        labelX=min(4.3,(.96-b.Position(1))/b.Position(3));
        b.Label.Units='normalized';b.Label.Position=[labelX .5 0];
    end
end
print(f,[name '.png'],'-dpng','-r600','-painters');
print(f,[name '.pdf'],'-dpdf','-painters');
print(f,[name '.svg'],'-dsvg','-painters');savefig(f,[name '.fig']);close(f);
fprintf('PAPER_FIGURE %s\n',stem);
end
function t=commas(n)
t=char(string(n));t=regexprep(t,'(?<=\d)(?=(\d{3})+$)',',');
end
