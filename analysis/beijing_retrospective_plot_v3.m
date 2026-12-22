function beijing_retrospective_plot_v3(which)
% Actual buffered-month historical reconstruction figures, separate task.
% Modes: 'all','performance','shap'; 'mainshap' draws only complete shared39
% weather PM/O3 class contribution and summary, without other-context inputs.
% 'interaction' draws only the sealed conditional-context exact pair figures.
% 'conditional' shows ordinary O3 attribution in the completed PM+O3 model.
% 'composition' shows four completed PM information sets without physics.
% 'chemicalinteraction' reads the independently audited exact-pair sensitivity.
if nargin<1,which="all";end
which=string(which);
root='E:/2026论文3/outputs/beijing_optimization_20261117';
out=fullfile(root,'retrospective_figures');if ~isfolder(out),mkdir(out);end
dataOut=fullfile(out,'plot_data');if ~isfolder(dataOut),mkdir(dataOut);end
captions=strings(0,1);
metricFile=fullfile(root,'blocked_interpolation','evaluation','metrics_all_groups.csv');
gainFile=fullfile(root,'blocked_interpolation','evaluation','paired_gain_CI.csv');
if ismember(which,["all","performance"]) && isfile(metricFile)
    performance(readCsv(metricFile),out,dataOut);
    captions(end+1)="图1 历史留月块重建的模型表现。五外折按整月划分且训练与测试至少间隔15日，同日所有站点同侧。PM和O3天气面板分别使用完整118344及117657条目标有效站点日；化学敏感性统一115891条PM/O3有效共同键。点和数字为完整OOF的R2，配套表同时给出RMSE、MAE、偏差及样本数。39/44/47指非站点输入，另有70站名版本列。日历站点控制基线为81列，包含11日历字段；同折Ridge在各训练折独立标准化。";
end
if ismember(which,["all","performance"]) && isfile(gainFile)
    weatherIncrement(readCsv(gainFile),out,dataOut);
    captions(end+1)="图2 历史留月块任务中气象输入相对日历站点控制的配对RMSE增益。参考与新模型的同一留出行逐键配对；主区间为2000次14日整日期块重抽样，固定OOF预测不重训。正值为误差降低。全部研究期与2018—2024共同观测范围分别列报，均属于历史重建任务。7日和28日块敏感性保存在完整作图数据，不与跨年向前任务混称同一改进。";
end
explain=fullfile(root,'retrospective_explanations');
classFile=fullfile(explain,'各气象类别内贡献_完整与共同队列.csv');
if ismember(which,["all","shap","mainshap"]) && isfile(classFile)
    c=readCsv(classFile);
    classContribution(c,"shared39",out,dataOut);
    captions(end+1)="图3 历史留月块原39项路线的类别内相对气象贡献。PM与O3使用115891条共同有效OOF记录，C1/C2沿用原分季纯物理K-means标签。分母为完整21气象组的平均绝对分组SHAP之和；时间、站点及化学组不并入气象。数字为各类前三名，黑框为第一，图示为各类前三并集，图示项目列和不要求100%。";
    if which~="mainshap"
        classContribution(c,"physics44",out,dataOut);
        classContribution(c,"physics47",out,dataOut);
        totalComposition(c,out,dataOut);
        captions(end+1)="图S2和图S3分别为44项和47项物理增强PM模型的类别内贡献，仍使用115891条共同有效队列和原气象类别。完整气象分母分别为22组和23组，夜BLH等输入与同物理组有符号SHAP先合并再求平均绝对值。";
        captions(end+1)="图5 PM模型在115891条相同OOF记录上的总归因组成。各预定义组先求平均绝对SHAP，再按weather、chemical和control累加；分母为全部分组平均绝对贡献之和，不是污染浓度或R2百分比。由各气象类别组重要性按n加权恢复完整共同队列。O3、CO、NO2、SO2属于化学组，时间与站点控制另列。";
    end
end
if which=="composition" && isfile(classFile)
    totalComposition(readCsv(classFile),out,dataOut);
    captions(end+1)="图5 PM模型在115891条相同OOF记录上的总归因组成。各预定义组先求平均绝对SHAP，再按weather、chemical和control累加；分母为全部分组平均绝对贡献之和，不是污染浓度或R2百分比。由各气象类别组重要性按n加权恢复完整共同队列。O3、CO、NO2、SO2属于化学组，时间与站点控制另列。";
end
drawFile=fullfile(explain,'SHAP摘要绘图_完整OOF排名与颜色分位.csv');
rankFile=fullfile(explain,'全OOF总体与分季贡献.csv');
if ismember(which,["all","shap","mainshap"]) && isfile(drawFile) && isfile(rankFile)
    d=readCsv(drawFile);r=readCsv(rankFile);
    shapSummary(d,r,"shared39",out,dataOut);
    captions(end+1)="图4 历史留月块39项双目标SHAP摘要。排名由完整目标有效OOF统计；每研究年季节最多50条记录的预定抽样只用于显示，10年每变量最多2000点。直接使用完整OOF平均秩颜色分位，未按展示点重算；风向圆周组用灰色。横轴为相对各折训练基准的有符号浓度贡献。";
    if which~="mainshap"
        shapSummary(d,r,"physics44",out,dataOut);
        shapSummary(d,r,"physics47",out,dataOut);
        captions(end+1)="图S4及图S5分别为44项和47项PM物理增强路线摘要。完整目标队列用于排名，展示抽样及颜色口径与图4相同。同组包含日/夜或均值/最大值等多个量时，颜色仅代表源CSV列报的代表变量。";
    end
end
if ismember(which,["all","shap","conditional"]) && isfile(drawFile) && isfile(rankFile) && isfile(classFile)
    conditionalSummary(readCsv(drawFile),readCsv(rankFile),readCsv(classFile),out,dataOut);
    captions(end+1)="图7 历史留月块PM同日臭氧条件模型的普通SHAP摘要。115891条PM与O3共同有效完整OOF用于22个非control组（21气象组及同日O3化学组）的排序；图示其前14组，同日O3明确标为化学变量。每研究年季节最多50条记录的预定抽样只用于显示，直接使用完整OOF平均秩颜色分位；风向组用灰色。横轴为有符号普通SHAP浓度贡献，包含分配到该变量的交互贡献，与图9的精确主效应对角线不同。另表给出8类O3在22个非control组中的mean|SHAP|、排序及份额，未改变图3中21气象组分母。";
end
pairFile=fullfile(explain,'interactions','物理分箱交互与样本支持.csv');
if ismember(which,["all","shap","interaction"]) && isfile(pairFile)
    assert(isfile(fullfile(explain,'interactions','complete.json')),'Exact pair context must be sealed before rendering.');
    interactionFigures(readCsv(pairFile),out,dataOut);
    captions(end+1)="图6 历史留月块条件PM模型的精确RH–O3交互及观测支持。RH固定10个百分点、O3固定25微克每立方米；末列包含全部O3>300观测，按分类溢出箱以25单位宽显示；内部浓度分箱按右闭区间统计。红蓝表示对称交互项2Phi的正负，发散色标据支持格实际最大绝对均值对称确定，没有截尾。灰格为少于30记录或10日期。黑点表示固定OOF格均值的2000次14日整日期块95%区间不跨0，且至少5块、1900次有数据；这不是100次重拟合阈值区间。右图色标为log10记录数，全部115891条共同有效记录均保留。";
    captions(end+1)="图S1为四季精确交互，物理分箱、样本支持、黑点与图6相同；四季共享据真实支持格确定的同一发散色标。末列为O3>300分类溢出箱，内部浓度分箱为右闭区间；空格和支持不足格不外推。";
end
chemicalFolder=fullfile(root,'chemical_interaction_sensitivity');
if ismember(which,["all","shap","chemicalinteraction"]) && isfile(fullfile(chemicalFolder,'unified_physical_bins.csv'))
    assert(isfile(fullfile(chemicalFolder,'complete.json')) && isfile(fullfile(chemicalFolder,'independent_audit.json')));
    check=jsondecode(fileread(fullfile(chemicalFolder,'independent_audit.json')));
    assert(strcmp(check.status,'passed') && check.reference_n==115891 && check.new_model_fits==0);
    chemicalInteraction(readCsv(fullfile(chemicalFolder,'unified_physical_bins.csv')),out,dataOut);
    captions(end+1)="图8 RH–O3精确交互对污染背景信息的敏感性。原条件路线和加入同日CO、NO2、SO2的路线均为同一115891条完整OOF记录，沿用相同分季气象类。上排共用由实际支持格确定的对称色标；下左为共同样本数log10，下右为逐行含气体路线2Phi减原条件路线2Phi的均值，并使用独立对称色标。RH为10个百分点、O3为25微克每立方米右闭分箱，末格严格>300且包括全部溢出记录。灰格表示少于30记录或10日期；黑点为固定OOF均值的2000次14日期块逐格95%区间不跨0，且至少5块和1900次非空重抽样。该区间不重拟合模型，不是图9的100次重拟合阈值区间。两路线信息集和各自独立内层选定的树参数同时改变，差值表示模型路线敏感性，不是孤立的因果调整。";
end
rawFile=fullfile(explain,'逐特征原始SHAP贡献_完整OOF.csv');
if ismember(which,["all","shap"]) && isfile(rawFile)
    rawPhysics(readCsv(rawFile),out,dataOut);
    captions(end+1)="图S6 五项新增扩散量的原始变量平均绝对SHAP。44项与47项PM路线均使用118344条完整目标有效OOF；变量为标量风、风矢量一致性、日内夜间时段（01–06、21–24时）BLH均值、全天BLH第25百分位及逐小时通风系数日均。此处为原始输入贡献，不是合并物理组贡献，单位为目标浓度；相关变量可分摊模型归因。";
end
if ~isempty(captions)
    fid=fopen(fullfile(out,['图注_' char(which) '.txt']),'w','n','UTF-8');assert(fid>=0);
    clean=onCleanup(@()fclose(fid));for i=1:numel(captions),fprintf(fid,'%s\n\n',captions(i));end;clear clean;
end
end

function performance(m,out,dataOut)
task="buffered_month_interpolation";assert(all(m.task==task));
pmContexts=["CPM__calendar_site_only","CPM__weather__shared39","CPM__weather__shared39",...
    "CPM__weather__physics44","CPM__weather__physics47"];
pmFamily=["XGBoost","Ridge","XGBoost","XGBoost","XGBoost"];
pmNames=["日历与站点控制","39项 同折Ridge","39项 气象","44项 扩散增强","47项 物理增强"];
oContexts=["CO3__calendar_site_only","CO3__weather__shared39","CO3__weather__shared39"];
oFamily=["XGBoost","Ridge","XGBoost"];oNames=["日历与站点控制","39项 同折Ridge","39项 气象"];
chemContexts=["CPM__weather__shared39","CPM__conditional_O3__shared39",...
    "CPM__conditional_O3__shared39","CPM__chemical_controls","CPM__chemical_plus_O3"];
chemFamilies=["XGBoost","Ridge","XGBoost","XGBoost","XGBoost"];
chemNames=["39项 气象","39项＋O_3 同折Ridge","39项 气象＋O_3","39项 气象＋3气体","39项 气象＋3气体＋O_3"];
pm=metricRows(m,pmContexts,pmFamily,"all_eligible_source");assert(all(pm.n==118344));
oz=metricRows(m,oContexts,oFamily,"all_eligible_source");assert(all(oz.n==117657));
chem=metricRows(m,chemContexts,chemFamilies,"paired_PM_O3_full_115891");assert(all(chem.n==115891));
f=paper(17,14.4);
metricPanel(style(f,[.24 .59 .25 .32]),pm,pmNames,'(a) PM_{2.5} 历史重建',...
    [.3 .32 .34;.48 .49 .50;.10 .35 .53;.11 .44 .31;.46 .29 .58]);
metricPanel(style(f,[.735 .59 .23 .32]),oz,oNames,'(b) O_3 历史重建',...
    [.3 .32 .34;.48 .49 .50;.69 .32 .12]);
metricPanel(style(f,[.31 .13 .64 .30]),chem,chemNames,'(c) 同一共同队列的化学敏感性',...
    [.10 .35 .53;.48 .49 .50;.17 .47 .66;.57 .28 .47;.69 .32 .12]);
savePaper(f,out,'Fig01_历史留月块模型验证_R2');
writetable(pm,fullfile(dataOut,'Fig01_PM完整118344.csv'),'Encoding','UTF-8');
writetable(oz,fullfile(dataOut,'Fig01_O3完整117657.csv'),'Encoding','UTF-8');
writetable(chem,fullfile(dataOut,'Fig01_化学共同115891.csv'),'Encoding','UTF-8');
end
function metricPanel(a,t,names,heading,colors)
hold(a,'on');
for i=1:height(t)
    marker='o';face=colors(i,:);if t.family(i)=="Ridge",marker='^';face='white';end
    plot(a,t.R2(i),i,'LineStyle','none','Marker',marker,'MarkerSize',5,...
        'MarkerEdgeColor',colors(i,:),'MarkerFaceColor',face,'LineWidth',1);
    x=t.R2(i)+.035;align='left';if t.R2(i)>.80,x=t.R2(i)-.035;align='right';end
    text(a,x,i,sprintf('%.3f',t.R2(i)),'HorizontalAlignment',align,...
        'VerticalAlignment','middle','FontName','Times New Roman','FontSize',8);
end
lo=min(0,.1*floor(min(t.R2)/.1));set(a,'YDir','reverse','YTick',1:height(t),...
    'YTickLabel',names,'TickLabelInterpreter','tex','FontName','宋体','FontSize',8,...
    'YLim',[.4 height(t)+.6],'XLim',[lo 1]);xline(a,0,':','Color',[.5 .5 .5]);
xlabel(a,'R^2','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');
title(a,{heading,sprintf('n = %s',commas(t.n(1)))},'FontName','宋体',...
    'FontSize',9,'FontWeight','normal','Interpreter','tex');
end
function rows=metricRows(m,contexts,families,cohort)
rows=m([],:);
for i=1:numel(contexts)
    p=m(m.context==contexts(i)&m.family==families(i)&m.cohort==cohort&...
        m.scope=="all"&m.group=="all",:);assert(height(p)==1,'Missing/duplicate historical metric row.');
    rows=[rows;p]; %#ok<AGROW>
end
end

function weatherIncrement(t,out,dataOut)
rows=t([],:);names=strings(0,1);colors=zeros(0,3);
for target=["CPM","CO3"]
    for cohort=["all_eligible_source","research_years_2018_2024_common"]
        p=t(t.contrast=="weather_beyond_calendar_and_site"&t.target==target&...
            t.cohort==cohort&t.scope=="all"&t.group=="all"&t.block_days==14,:);
        assert(height(p)==1,'Expected one same-task weather versus calendar gain row.');rows=[rows;p]; %#ok<AGROW>
        if target=="CPM",poll='PM_{2.5}';col=[.10 .35 .53];else,poll='O_3';col=[.69 .32 .12];end
        if cohort=="all_eligible_source",period='全期';else,period='2018—2024';end
        names(end+1)=sprintf('%s %s  n=%s',poll,period,commas(p.n));colors(end+1,:)=col;
    end
end
f=paper(17,7.8);a=style(f,[.35 .20 .60 .68]);hold(a,'on');
for i=1:height(rows)
    plot(a,[rows.RMSE_gain_lo95(i) rows.RMSE_gain_hi95(i)],[i i],'-','Color',colors(i,:),'LineWidth',1.3);
    plot(a,rows.RMSE_gain(i),i,'o','MarkerFaceColor',colors(i,:),'MarkerEdgeColor',colors(i,:),'MarkerSize',5);
end
xline(a,0,'k:','LineWidth',.65);set(a,'YDir','reverse','YTick',1:4,'YTickLabel',names,...
    'TickLabelInterpreter','tex','FontName','宋体','FontSize',8,'YLim',[.4 4.6]);
xlabel(a,'气象输入的配对RMSE增益 / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8.5);
title(a,'历史留月块  日历站点控制＋气象','FontName','宋体','Interpreter','none','FontSize',9,'FontWeight','normal');
savePaper(f,out,'Fig02_气象相对日历站点的配对误差增益');
writetable(rows,fullfile(dataOut,'Fig02_14日块主增益.csv'),'Encoding','UTF-8');
writetable(t(t.contrast=="weather_beyond_calendar_and_site",:),...
    fullfile(dataOut,'Fig02_全部7_14_28日块敏感性.csv'),'Encoding','UTF-8');
end

function classContribution(c,block,out,dataOut)
targets=["CPM","CO3"];if block~="shared39",targets="CPM";end
contexts=targets+"__weather__"+block;
z=c(ismember(c.context,contexts)&c.kind=="weather"&c.cohort=="paired_targets",:);
assert(~isempty(z));codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
names=["春C1","春C2","夏C1","夏C2","秋C1","秋C2","冬C1","冬C2"];
features=unique(z.feature_group(z.weather_rank<=3),'stable');
preferred=["相对湿度","边界层高度","前期边界层高度","前期降水","前期七日降水",...
    "海平面气压","近地面风速","近地面风向","风矢量一致性","气温","前期气温","太阳辐射",...
    "前期太阳辐射","温湿耦合代理","通风耦合代理","露点温度"];
features=[preferred(ismember(preferred,features)),features(~ismember(features,preferred))'];
nt=numel(targets);h=max(8,2+.43*numel(features));if nt==2,h=max(13.8,2*h);end
f=paper(17,min(23,h));cmax=max(45,5*ceil(max(z.contribution_pct_weather)/5));counts=table();
for k=1:nt
    p=z(z.target==targets(k),:);v=nan(numel(features),8);r=v;n=0;
    for j=1:8
        q=p(p.Regime_code==codes(j),:);assert(abs(sum(q.contribution_pct_weather)-100)<1e-5);
        ng=21;if block=="physics44",ng=22;elseif block=="physics47",ng=23;end
        assert(height(q)==ng && numel(unique(q.n))==1);n=n+q.n(1);
        piece=q(1,{'context','target','Regime_code','n','n_dates'});piece.weather_groups=ng;
        if isempty(counts),counts=piece;else,counts=[counts;piece];end %#ok<AGROW>
        for i=1:numel(features)
            row=q(q.feature_group==features(i),:);assert(height(row)==1);
            v(i,j)=row.contribution_pct_weather;r(i,j)=row.weather_rank;
        end
    end
    assert(n==115891);
    if nt==2,pos=[.24 .555-(k-1)*.455 .62 .365];else,pos=[.24 .15 .62 .74];end
    a=style(f,pos);imagesc(a,v);hold(a,'on');clim(a,[0 cmax]);colormap(a,parula(256));
    set(a,'XTick',1:8,'XTickLabel',names,'YTick',1:numel(features),'YTickLabel',features,...
        'FontName','宋体','FontSize',8,'TickLength',[0 0],'TickLabelInterpreter','none');
    for i=1:numel(features)
        for j=1:8
            if r(i,j)<=3
                ink='white';if v(i,j)>.69*cmax,ink='black';end
                text(a,j,i,sprintf('%.1f',v(i,j)),'HorizontalAlignment','center','Color',ink,'FontName','Times New Roman','FontSize',8);
                if r(i,j)==1,rectangle(a,'Position',[j-.48 i-.48 .96 .96],'EdgeColor','k','LineWidth',1.05);end
            end
        end
    end
    for boundary=[2.5 4.5 6.5],xline(a,boundary,'w-','LineWidth',1.3);end
    poll='PM_{2.5}';if targets(k)=="CO3",poll='O_3 MDA8';end
    title(a,sprintf('(%c) %s  历史留月块','a'+k-1,poll),'FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
end
b=colorbar(a,'Position',[.89 .18 .015 .66]);b.Label.String='气象组内相对贡献 / %';b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='none';
if block=="shared39",stem='Fig03_历史同气象类别内贡献_原39项';
elseif block=="physics44",stem='FigS2_历史同气象类别内贡献_扩散44项';
else,stem='FigS3_历史同气象类别内贡献_物理47项';end
savePaper(f,out,stem);writetable(z,fullfile(dataOut,[stem '_完整气象组.csv']),'Encoding','UTF-8');
writetable(counts,fullfile(dataOut,[stem '_各类样本数.csv']),'Encoding','UTF-8');
end

function shapSummary(d,r,block,out,dataOut)
targets=["CPM","CO3"];if block~="shared39",targets="CPM";end
contexts=targets+"__weather__"+block;
d=d(ismember(d.context,contexts)&d.kind=="weather",:);
r=r(ismember(r.context,contexts)&r.kind=="weather"&r.scope=="all",:);assert(~isempty(d));
f=paper(17,12.8);nt=numel(targets);
for t=1:nt
    z=d(d.target==targets(t),:);order=sortrows(r(r.target==targets(t),:),'mean_abs_SHAP','descend');
    order=order(1:min(14,height(order)),:);
    if nt==2,pos=[.225+(t-1)*.48 .21 .25 .69];else,pos=[.29 .21 .65 .69];end
    a=style(f,pos);hold(a,'on');rng(20261116);
    for k=1:height(order)
        p=z(z.feature_group==order.feature_group(k),:);assert(~isempty(p) && height(p)<=2000);
        j=swarm(p.SHAP);color=p.color_percentile_full_OOF;good=isfinite(color);
        if any(good),scatter(a,p.SHAP(good),k+j(good),3,color(good),'filled');end
        if any(~good),scatter(a,p.SHAP(~good),k+j(~good),3,[.46 .48 .51],'filled');end
    end
    xline(a,0,'Color',[.35 .35 .35],'LineWidth',.6);colormap(a,diverging(256));clim(a,[0 1]);
    set(a,'YDir','reverse','YTick',1:height(order),'YTickLabel',order.feature_group,'YLim',[.3 height(order)+.7],...
        'FontName','宋体','FontSize',7.8,'TickLabelInterpreter','none');
    xlabel(a,'SHAP贡献 / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8.5);
    poll='PM_{2.5}';if targets(t)=="CO3",poll='O_3 MDA8';end
    title(a,sprintf('(%c) %s  n=%s','a'+t-1,poll,commas(order.n(1))),...
        'FontName','Times New Roman','Interpreter','tex','FontSize',9,'FontWeight','normal');
end
a=axes(f,'Position',[.37 .025 .28 .01],'Visible','off');colormap(a,diverging(256));clim(a,[0 1]);
b=colorbar(a,'southoutside','Position',[.37 .034 .28 .008]);b.Ticks=[0 1];b.TickLabels={'低','高'};b.FontName='宋体';b.FontSize=7.5;
b.Label.String='变量在完整OOF中的取值分位数';b.Label.FontName='宋体';b.Label.FontSize=7.5;b.Label.Interpreter='none';
if block=="shared39",stem='Fig04_历史双目标SHAP摘要_原39项';
elseif block=="physics44",stem='FigS4_历史PM_SHAP摘要_扩散44项';
else,stem='FigS5_历史PM_SHAP摘要_物理47项';end
savePaper(f,out,stem);writetable(d,fullfile(dataOut,[stem '_仅展示抽样.csv']),'Encoding','UTF-8');
writetable(r,fullfile(dataOut,[stem '_完整气象排名.csv']),'Encoding','UTF-8');
end

function conditionalSummary(d,r,c,out,dataOut)
context="CPM__conditional_O3__shared39";ozone="同日O₃";
d=d(d.context==context & d.kind~="control",:);
r=r(r.context==context & r.scope=="all" & r.kind~="control",:);
assert(height(r)==22 && sum(r.kind=="weather")==21 && sum(r.kind=="chemical")==1);
assert(all(r.n==115891) && all(d.target=="CPM"));
r=sortrows(r,'mean_abs_SHAP','descend');r.rank_in_noncontrol=(1:height(r))';
r.pct_noncontrol=100*r.mean_abs_SHAP/sum(r.mean_abs_SHAP);
order=r(1:min(14,height(r)),:);
assert(any(order.feature_group==ozone),'Same-day O3 must appear among the actual top14 non-control groups.');
assert(all(r.kind(r.feature_group==ozone)=="chemical"));
f=paper(17,12.8);a=style(f,[.28 .21 .66 .69]);hold(a,'on');rng(20261116);
for k=1:height(order)
    p=d(d.feature_group==order.feature_group(k),:);assert(~isempty(p) && height(p)<=2000);
    assert(all(abs(p.mean_abs_all_OOF-order.mean_abs_SHAP(k))<1e-7));
    j=swarm(p.SHAP);color=p.color_percentile_full_OOF;good=isfinite(color);
    if any(good),scatter(a,p.SHAP(good),k+j(good),3,color(good),'filled');end
    if any(~good),scatter(a,p.SHAP(~good),k+j(~good),3,[.46 .48 .51],'filled');end
end
labels=order.feature_group;labels(labels==ozone)="同日O_3（化学）";
xline(a,0,'Color',[.35 .35 .35],'LineWidth',.6);colormap(a,diverging(256));clim(a,[0 1]);
set(a,'YDir','reverse','YTick',1:height(order),'YTickLabel',labels,'YLim',[.3 height(order)+.7],...
    'FontName','宋体','FontSize',8,'TickLabelInterpreter','tex');
xlabel(a,'普通SHAP贡献 / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8.5);
title(a,{'PM_{2.5} 同日臭氧条件模型','n = 115,891'},'FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
ax=axes(f,'Position',[.37 .025 .28 .01],'Visible','off');colormap(ax,diverging(256));clim(ax,[0 1]);
b=colorbar(ax,'southoutside','Position',[.37 .034 .28 .008]);b.Ticks=[0 1];b.TickLabels={'低','高'};b.FontName='宋体';b.FontSize=7.5;
b.Label.String='变量在完整OOF中的取值分位数';b.Label.FontName='宋体';b.Label.FontSize=7.5;b.Label.Interpreter='none';
stem='Fig07_历史PM同日臭氧条件模型SHAP摘要';savePaper(f,out,stem);
writetable(d(ismember(d.feature_group,order.feature_group),:),fullfile(dataOut,[stem '_仅展示抽样.csv']),'Encoding','UTF-8');
writetable(r,fullfile(dataOut,[stem '_完整22组排名.csv']),'Encoding','UTF-8');
z=c(c.context==context & c.cohort=="paired_targets" & c.kind~="control",:);
codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
detail=table();rows=table();
for k=1:numel(codes)
    q=sortrows(z(z.Regime_code==codes(k),:),'mean_abs_SHAP','descend');
    assert(height(q)==22 && sum(q.kind=="weather")==21 && sum(q.kind=="chemical")==1);
    assert(numel(unique(q.n))==1);
    q.rank_in_noncontrol=(1:height(q))';q.pct_noncontrol=100*q.mean_abs_SHAP/sum(q.mean_abs_SHAP);
    o=q(q.feature_group==ozone,:);assert(height(o)==1 && o.kind=="chemical");
    if isempty(detail),detail=q;rows=o;else,detail=[detail;q];rows=[rows;o];end %#ok<AGROW>
end
assert(sum(rows.n)==115891);
writetable(rows,fullfile(dataOut,'Fig07_八气象类别中同日O3普通贡献_22非控制组.csv'),'Encoding','UTF-8');
writetable(detail,fullfile(dataOut,'Fig07_八气象类别完整22非控制组排名.csv'),'Encoding','UTF-8');
end

function totalComposition(c,out,dataOut)
contexts=["CPM__weather__shared39","CPM__conditional_O3__shared39","CPM__chemical_controls","CPM__chemical_plus_O3"];
names=["39项 气象","39项 气象＋O_3","39项 气象＋3气体","39项 气象＋3气体＋O_3"];
kinds=["weather","chemical","control"];shares=zeros(4,3);detail=table();
for k=1:4
    p=c(c.context==contexts(k)&c.cohort=="paired_targets",:);groups=unique(p.feature_group,'stable');assert(~isempty(p));
    a=zeros(numel(groups),1);kind=strings(numel(groups),1);
    for j=1:numel(groups)
        q=p(p.feature_group==groups(j),:);assert(height(q)==8 && sum(q.n)==115891);
        a(j)=sum(q.n.*q.mean_abs_SHAP)/sum(q.n);kind(j)=q.kind(1);assert(ismember(kind(j),kinds));
    end
    for j=1:3,shares(k,j)=100*sum(a(kind==kinds(j)))/sum(a);end
    piece=table(repmat(contexts(k),numel(groups),1),groups,kind,a,100*a/sum(a),...
        'VariableNames',{'context','feature_group','kind','mean_abs_SHAP_common','pct_all_common'});
    if isempty(detail),detail=piece;else,detail=[detail;piece];end %#ok<AGROW>
end
assert(max(abs(sum(shares,2)-100))<1e-8);
f=paper(17,7.6);a=style(f,[.31 .24 .64 .64]);hold(a,'on');h=barh(a,1:4,shares,.60,'stacked');
colors=[.12 .36 .54;.65 .30 .15;.32 .34 .37];for j=1:3,h(j).FaceColor=colors(j,:);h(j).EdgeColor='none';end
for k=1:4
    left=0;for j=1:3
        if shares(k,j)>=6,text(a,left+shares(k,j)/2,k,sprintf('%.1f',shares(k,j)),...
            'Color','w','HorizontalAlignment','center','FontName','Times New Roman','FontSize',8.5);end
        left=left+shares(k,j);
    end
end
set(a,'YDir','reverse','YTick',1:4,'YTickLabel',names,'TickLabelInterpreter','tex','FontName','宋体',...
    'FontSize',8,'YLim',[.4 4.6],'XLim',[0 100],'XTick',0:25:100);
xlabel(a,'总归因组成 / %','FontName','宋体','FontSize',8.5,'Interpreter','none');
title(a,'PM_{2.5} 历史留月块  共同n=115,891','FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
legend(a,h,{'气象组','化学组','时间与站点控制组'},'Location','southoutside','Orientation','horizontal',...
    'FontName','宋体','FontSize',8,'Box','off','Interpreter','none');
savePaper(f,out,'Fig05_历史气象化学控制的总归因组成');writetable(detail,fullfile(dataOut,'Fig05_完整分组组成.csv'),'Encoding','UTF-8');
summary=table(contexts',shares(:,1),shares(:,2),shares(:,3),'VariableNames',{'context','weather_pct','chemical_pct','control_pct'});
writetable(summary,fullfile(dataOut,'Fig05_三类总组成.csv'),'Encoding','UTF-8');
end

function interactionFigures(t,out,dataOut)
assert(sum(t.n(t.season=="全部"))==115891);
supported=t.supported;values=t.pair_2phi_mean(supported);assert(~isempty(values));
limit=max(.5,.5*ceil(max(abs(values))/.5));
f=paper(17,8);a=style(f,[.09 .21 .34 .66]);interactionPanel(a,t(t.season=="全部",:),limit,true);
title(a,{'(a) 历史留月块精确交互','n = 115,891'},'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
b=colorbar(a,'Position',[.45 .23 .012 .60]);b.Label.String='平均2\Phi / (\mu g\cdot m^{-3})';b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
a=style(f,[.60 .21 .30 .66]);hold(a,'on');z=t(t.season=="全部",:);colormap(a,parula(256));
maxCount=ceil(log10(max(z.n)));clim(a,[0 maxCount]);
for k=1:height(z)
    xx=[z.display_o3_low(k) z.display_o3_high(k) z.display_o3_high(k) z.display_o3_low(k)];
    yy=[z.rh_low(k) z.rh_low(k) z.rh_high(k) z.rh_high(k)];
    if z.n(k)>0,patch(a,xx,yy,log10(z.n(k)),'EdgeColor','none');else,patch(a,xx,yy,[.92 .92 .92],'EdgeColor','none');end
end
physicalAxes(a);title(a,{'(b) 全部站点日支持量','n = 115,891'},'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
b=colorbar(a,'Position',[.92 .23 .012 .60]);b.Label.String='log_{10}(记录数)';b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
savePaper(f,out,'Fig06_历史湿度臭氧交互与样本支持');
seasons=["春季","夏季","秋季","冬季"];f=paper(17,13.7);
for k=1:4
    positions=[.09 .58 .34 .33;.58 .58 .32 .33;.09 .12 .34 .33;.58 .12 .32 .33];
    a=style(f,positions(k,:));interactionPanel(a,t(t.season==seasons(k),:),limit,true);
    title(a,sprintf('(%c) %s','a'+k-1,seasons(k)),'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','none');
end
b=colorbar(a,'Position',[.93 .23 .012 .55]);b.Label.String='平均2\Phi / (\mu g\cdot m^{-3})';b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
savePaper(f,out,'FigS1_历史四季湿度臭氧交互');
writetable(t,fullfile(dataOut,'Fig06_FigS1_完整物理格与支持CI.csv'),'Encoding','UTF-8');
end
function interactionPanel(a,z,limit,stippling)
hold(a,'on');colormap(a,diverging(257));clim(a,[-limit limit]);
for k=1:height(z)
    xx=[z.display_o3_low(k) z.display_o3_high(k) z.display_o3_high(k) z.display_o3_low(k)];
    yy=[z.rh_low(k) z.rh_low(k) z.rh_high(k) z.rh_high(k)];
    if z.supported(k)
        patch(a,xx,yy,z.pair_2phi_mean(k),'EdgeColor','none');
    else
        patch(a,xx,yy,[.9 .9 .9],'EdgeColor',[.82 .82 .82],'LineWidth',.2);
    end
    if stippling && z.CI_supported(k) && z.CI_does_not_cross_zero(k)
        assert(z.supported(k) && z.n_date_blocks(k)>=5 && z.resamples_with_data(k)>=1900);
        plot(a,mean(xx),mean(yy),'.','Color',[.05 .05 .05],'MarkerSize',4.5);
    end
end
physicalAxes(a);
end
function physicalAxes(a)
set(a,'XLim',[0 325],'YLim',[0 100],'XTick',[0 100 200 312.5],...
    'XTickLabel',{'0','100','200','>300'},'YTick',0:25:100,'Layer','top','TickLabelInterpreter','none');
xlabel(a,'O_3 MDA8 / (\mu g\cdot m^{-3})','FontName','Times New Roman','Interpreter','tex','FontSize',8.3);
ylabel(a,'相对湿度 / %','FontName','宋体','Interpreter','none','FontSize',8.3);
end

function chemicalInteraction(t,out,dataOut)
assert(height(t)==650 && sum(t.n(t.season=="全部"))==115891);
z=t(t.season=="全部",:);good=z.supported;
limits=[z.reference_mean(good);z.chemical_mean(good)];
limit=max(.5,.5*ceil(max(abs(limits))/.5));
deltaLimit=max(.5,.5*ceil(max(abs(z.difference_mean(good)))/.5));
f=paper(17,14.7);positions=[.09 .585 .32 .31;.59 .585 .30 .31;.09 .13 .32 .31;.59 .13 .30 .31];
a=style(f,positions(1,:));sensitivityPanel(a,z,"reference",limit);
title(a,{'(a) 原条件路线','n = 115,891'},'FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
a=style(f,positions(2,:));sensitivityPanel(a,z,"chemical",limit);
title(a,{'(b) 加入CO、NO_2、SO_2','n = 115,891'},'FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
b=colorbar(a,'Position',[.93 .61 .012 .25]);b.Label.String='平均2\Phi / (\mu g\cdot m^{-3})';
b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
a=style(f,positions(3,:));hold(a,'on');colormap(a,parula(256));clim(a,[0 ceil(log10(max(z.n)))]);
for k=1:height(z)
    xx=[z.display_o3_low(k) z.display_o3_high(k) z.display_o3_high(k) z.display_o3_low(k)];
    yy=[z.rh_low(k) z.rh_low(k) z.rh_high(k) z.rh_high(k)];
    if z.n(k)>0,patch(a,xx,yy,log10(z.n(k)),'EdgeColor','none');else,patch(a,xx,yy,[.92 .92 .92],'EdgeColor','none');end
end
physicalAxes(a);title(a,{'(c) 共同样本支持','n = 115,891'},'FontName','宋体','Interpreter','none','FontSize',9,'FontWeight','normal');
b=colorbar(a,'Position',[.45 .15 .012 .25]);b.Label.String='log_{10}(记录数)';
b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
a=style(f,positions(4,:));sensitivityPanel(a,z,"difference",deltaLimit);
title(a,{'(d) 交互差值','加入三气体后 - 原条件'},'FontName','宋体','Interpreter','none','FontSize',9,'FontWeight','normal');
b=colorbar(a,'Position',[.93 .15 .012 .25]);b.Label.String='平均\Delta(2\Phi) / (\mu g\cdot m^{-3})';
b.Label.FontName='宋体';b.Label.FontSize=8;b.Label.Interpreter='tex';
savePaper(f,out,'Fig08_历史RH_O3交互的化学背景敏感性');
writetable(t,fullfile(dataOut,'Fig08_完整共同分箱与三路区间.csv'),'Encoding','UTF-8');
end

function sensitivityPanel(a,z,prefix,limit)
hold(a,'on');colormap(a,diverging(257));clim(a,[-limit limit]);
for k=1:height(z)
    xx=[z.display_o3_low(k) z.display_o3_high(k) z.display_o3_high(k) z.display_o3_low(k)];
    yy=[z.rh_low(k) z.rh_low(k) z.rh_high(k) z.rh_high(k)];
    if z.supported(k),patch(a,xx,yy,z.(prefix+"_mean")(k),'EdgeColor','none');
    else,patch(a,xx,yy,[.90 .90 .90],'EdgeColor',[.82 .82 .82],'LineWidth',.2);end
    if z.(prefix+"_CI_supported")(k) && z.(prefix+"_nonzero_CI")(k)
        assert(z.supported(k) && z.n_date_blocks(k)>=5 && z.(prefix+"_nonempty_resamples")(k)>=1900);
        plot(a,mean(xx),mean(yy),'.','Color',[.05 .05 .05],'MarkerSize',4.5);
    end
end
physicalAxes(a);
end

function rawPhysics(t,out,dataOut)
fields=["phys_ws10_scalar_mean","phys_wind_vector_scalar_ratio","phys_blh_night_mean","phys_blh_p25","phys_ventilation_hourly_mean"];
names=["标量风日均","风矢量一致性","日内夜间时段BLH","全天BLH第25百分位","小时通风系数日均"];
contexts=["CPM__weather__physics44","CPM__weather__physics47"];v=nan(5,2);selected=t([],:);
for j=1:2
    for i=1:5
        p=t(t.context==contexts(j)&t.feature==fields(i),:);assert(height(p)==1 && p.n==118344);
        v(i,j)=p.mean_abs_SHAP;selected=[selected;p]; %#ok<AGROW>
    end
end
f=paper(17,8.5);a=style(f,[.31 .23 .63 .65]);hold(a,'on');h=barh(a,v,.65,'grouped');
h(1).FaceColor=[.12 .43 .31];h(2).FaceColor=[.46 .29 .58];h(1).EdgeColor='none';h(2).EdgeColor='none';
set(a,'YDir','reverse','YTick',1:5,'YTickLabel',names,'FontName','宋体','FontSize',8,'TickLabelInterpreter','none');
xlabel(a,'原始变量平均绝对SHAP / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8.5);
title(a,'PM_{2.5} 历史留月块  n=118,344','FontName','宋体','Interpreter','tex','FontSize',9,'FontWeight','normal');
lg=legend(a,h,{'44项扩散增强','47项物理增强'},'FontName','宋体','FontSize',8,...
    'Orientation','horizontal','Box','off','Interpreter','none');lg.Units='normalized';lg.Position=[.39 .025 .49 .055];
savePaper(f,out,'FigS6_五项扩散变量的原始贡献');
writetable(selected,fullfile(dataOut,'五项扩散变量_完整OOF原始贡献表.csv'),'Encoding','UTF-8');
end

function t=readCsv(path)
opts=detectImportOptions(path,'Encoding','UTF-8','VariableNamingRule','preserve');
identifiers=["context","target","spec","information_set","cohort","scope","group","family",...
    "route_id","reference_route","new_route","contrast","season","Regime_code",...
    "feature_group","kind","feature","representative"];
opts=setvartype(opts,intersect(string(opts.VariableNames),identifiers,'stable'),'string');
boolNames=["supported","CI_supported","CI_does_not_cross_zero","ozone_overflow",...
        "reference_CI_supported","reference_nonzero_CI","chemical_CI_supported","chemical_nonzero_CI",...
        "difference_CI_supported","difference_nonzero_CI"];
opts=setvartype(opts,intersect(string(opts.VariableNames),boolNames,'stable'),'string');
t=readtable(path,opts);
for name=boolNames
    if ismember(name,string(t.Properties.VariableNames)) && isstring(t.(name))
        t.(name)=ismember(lower(t.(name)),["true","1"]);
    end
end
end
function f=paper(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h],'Renderer','painters');
set(f,'PaperUnits','centimeters','PaperSize',[w h],'PaperPosition',[0 0 w h],'PaperPositionMode','manual','InvertHardcopy','off');
end
function a=style(f,pos)
a=axes(f,'Position',pos,'Box','off','FontName','Times New Roman','FontSize',8,'LineWidth',.6,'TickDir','out','TickLength',[.014 .014]);
end
function c=diverging(n)
anchors=[34 79 124;119 169 205;248 247 241;224 133 95;158 36 43]/255;
c=interp1(linspace(0,1,5),anchors,linspace(0,1,n));
end
function j=swarm(v)
edges=linspace(min(v)-1e-8,max(v)+1e-8,81);bin=discretize(v,edges);j=zeros(size(v));count=accumarray(bin,1,[80 1]);mx=max(count);
for k=1:80
    ids=find(bin==k);n=numel(ids);if n==0,continue,end
    ids=ids(randperm(n));j(ids)=linspace(-.35,.35,n)*(n/mx)^.5;
end
end
function savePaper(f,out,name)
for b=findobj(f,'Type','ColorBar')'
    if b.Position(4)>b.Position(3)
        x=min(4.3,(.96-b.Position(1))/b.Position(3));b.Label.Units='normalized';b.Label.Position=[x .5 0];
    end
end
drawnow;stem=fullfile(out,name);print(f,[stem '.png'],'-dpng','-r600','-painters');
print(f,[stem '.pdf'],'-dpdf','-painters');print(f,[stem '.svg'],'-dsvg','-painters');savefig(f,[stem '.fig']);close(f);
fprintf('HISTORICAL_PAPER_FIGURE %s\n',name);
end
function t=commas(n)
digits=sprintf('%.0f',n);first=mod(numel(digits)-1,3)+1;t=digits(1:first);
for k=first+1:3:numel(digits),t=[t ',' digits(k:k+2)];end
end
