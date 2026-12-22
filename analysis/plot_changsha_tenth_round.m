function plot_changsha_tenth_round
% Plot overall errors and paired high-rise dates for the same holdout records.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'outputs','changsha_xgb_optimization_fixed_holdout');
folder=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','模型优化','第十轮优化');
data=readtable(fullfile(out,'tenth_round','predictions.csv'),'Encoding','UTF-8','TextType','string');
risk=readtable(fullfile(out,'tenth_round_risk','predictions.csv'),'Encoding','UTF-8','TextType','string');
fields={'source_excel_row','Date','Site','CPM','adaptive_weights'};
assert(isequal(data(:,fields),risk(:,fields)) && height(data)==7304);
data.city_jump_risk=risk.city_jump_risk;
hourlyFile=fullfile(out,'tenth_round_risk_hourly','predictions.csv');
if isfile(hourlyFile)
    hourlyRisk=readtable(hourlyFile,'Encoding','UTF-8','TextType','string');
    assert(isequal(data(:,fields),hourlyRisk(:,fields)));
    data.city_jump_risk_hourly=hourlyRisk.city_jump_risk_hourly;
end
models=["adaptive_weights","daily_residual","city_jump_risk","hourly_residual","city_jump_risk_hourly"];
labels=["第八轮","日值残差修正","日值风险修正","小时气象残差修正","小时气象风险修正"];
palette=[.25 .28 .32;.07 .36 .56;.68 .28 .12;.15 .49 .40;.47 .26 .64];
markers='osd^v';
available=ismember(models,data.Properties.VariableNames);
models=models(available);
labels=labels(available);
palette=palette(available,:);
markers=markers(available);

raw=readtable(fullfile(root,'outputs','changsha_kmeans_for_advisor_annotated_20261106', ...
    '长沙全部站点_Kmeans聚类结果.csv'),'Encoding','UTF-8','TextType','string');
rawDay=daysFromTable(raw.Date);
day=daysFromTable(data.Date);
firstDay=min(day);
threshold=prctile(raw.CPM(rawDay<firstDay),90);
assert(threshold==87);
keys=@(when,site) string(when,'yyyy-MM-dd')+"/"+string(site);
[hasPrior,priorRows]=ismember(keys(day-days(1),data.Site),keys(rawDay,raw.Site));
prior=nan(height(data),1);
prior(hasPrior)=raw.CPM(priorRows(hasPrior));
rise=data.CPM>=threshold & data.CPM-prior>70;
assert(nnz(rise)==52 && numel(unique(day(rise)))==8);
[groups,byDay]=findgroups(day(rise));
errors=abs(data{:,cellstr(models)}-data.CPM);
rmse=sqrt(mean(errors.^2,1));
event=zeros(numel(byDay),numel(models));
for i=1:numel(models)
    event(:,i)=splitapply(@mean,errors(rise,i),groups);
end

scoreA=readtable(fullfile(folder,'第十轮_日期残差_统一验证.csv'),'Encoding','UTF-8','TextType','string');
scoreB=readtable(fullfile(folder,'第十轮_骤升风险_验证表.csv'),'Encoding','UTF-8','TextType','string');
ref=[scoreA.RMSE(scoreA.scope=="全部" & scoreA.model==models(1)), ...
     scoreA.RMSE(scoreA.scope=="全部" & scoreA.model==models(2)), ...
     scoreB.RMSE(scoreB.scope=="全部" & scoreB.model==models(3) & scoreB.date_filter=="全部日期")];
assert(all(abs(rmse(1:3)-ref)<1e-9));
eventA=readtable(fullfile(folder,'第十轮_日期残差_骤升回落验证.csv'),'Encoding','UTF-8','TextType','string');
eventB=readtable(fullfile(folder,'第十轮_骤升风险_事件误差.csv'),'Encoding','UTF-8','TextType','string');
ref=[eventA.date_MAE(eventA.scope=="高浓度骤升" & eventA.model==models(1)), ...
     eventA.date_MAE(eventA.scope=="高浓度骤升" & eventA.model==models(2)), ...
     eventB.date_MAE(eventB.scope=="高浓度骤升" & eventB.model==models(3))];
assert(all(abs(mean(event(:,1:3),1)-ref)<1e-9));
for model=["hourly_residual","city_jump_risk_hourly"]
    column=find(models==model);
    if isempty(column)
        continue
    end
    if model=="hourly_residual"
        metric=scoreA;
        rises=eventA;
    else
        metric=readtable(fullfile(folder,'第十轮_骤升风险_逐小时_验证表.csv'),'Encoding','UTF-8','TextType','string');
        metric=metric(metric.date_filter=="全部日期",:);
        rises=readtable(fullfile(folder,'第十轮_骤升风险_逐小时_事件误差.csv'),'Encoding','UTF-8','TextType','string');
    end
    assert(abs(rmse(column)-metric.RMSE(metric.scope=="全部" & metric.model==model))<1e-9);
    assert(abs(mean(event(:,column))-rises.date_MAE(rises.scope=="高浓度骤升" & rises.model==model))<1e-9);
end

shape=[19 8.35];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
a=axes(f,'Position',[.235 .21 .285 .59]);
b=axes(f,'Position',[.635 .21 .33 .59]);
for ax=[a b]
    set(ax,'FontName','Times New Roman','FontSize',8.4,'Box','off','TickDir','out', ...
        'LineWidth',.7,'YDir','reverse','Layer','top','XGrid','on','GridColor',[.8 .82 .83],'GridAlpha',.55);
    hold(ax,'on');
end
set(a,'YTick',1:numel(models),'YTickLabel',[], 'TickLength',[.012 .012]);
ylim(a,[.5 numel(models)+.5]);
limits=[min(rmse)-.16 max(rmse)+.24];
xlim(a,limits);
xline(a,rmse(1),'--','LineWidth',.9,'Color',[.46 .47 .49]);
for i=1:numel(models)
    point(a,rmse(i),i,markers(i),palette(i,:));
    text(a,rmse(i)+.035,i,sprintf('%.2f',rmse(i)), ...
        'VerticalAlignment','middle','FontName','Times New Roman','FontSize',8.8,'Color',palette(i,:));
    text(a,limits(1)-.035*diff(limits),i,labels(i), ...
        'HorizontalAlignment','right','FontName','宋体','FontSize',8.5,'Clipping','off');
end
xtickformat(a,'%.1f');
title(a,'(a) 全部站点日（7,304 条）','FontName','宋体','FontSize',9.7,'FontWeight','normal');
xlabel(a,'RMSE（原表尺度）','FontName','宋体','FontSize',8.7);

for i=1:numel(byDay)
    plot(b,[min(event(i,:)) max(event(i,:))],[i i],'-','Color',[.76 .77 .78],'LineWidth',.95);
end
offset=linspace(-.13,.13,numel(models));
legendPts=gobjects(1,numel(models));
for i=1:numel(models)
    legendPts(i)=point(b,event(:,i),(1:numel(byDay))'+offset(i),markers(i),palette(i,:));
end
lim=ceil((max(event,[],'all')+3)/20)*20;
xlim(b,[0 lim]);
ylim(b,[.5 numel(byDay)+.5]);
set(b,'YTick',1:numel(byDay),'YTickLabel',cellstr(string(byDay,'yy-MM-dd')));
title(b,'(b) 高浓度骤升（8 日）','FontName','宋体','FontSize',9.7,'FontWeight','normal');
xlabel(b,'当日入选站点的 MAE（原表尺度）','FontName','宋体','FontSize',8.7);
legend(b,legendPts,cellstr(labels),'Orientation','horizontal','Box','off', ...
    'Units','normalized','Position',[.17 .89 .77 .048],'FontName','宋体','FontSize',8.5);
annotation(f,'textbox',[.10 .043 .85 .068],'EdgeColor','none','FontName','宋体','FontSize',8.2, ...
    'String','骤升站点日满足实测 PM_{2.5} ≥ 训练期第 90 百分位，且较前一日升高超过 70。', ...
    'Interpreter','tex','HorizontalAlignment','center');
path=fullfile(folder,'长沙第十轮_整体与骤升日预测误差');
print(f,[path '.png'],'-dpng','-r600');
exportgraphics(f,[path '.pdf'],'ContentType','vector');
savefig(f,[path '.fig']);
close(f);
fprintf('Figure recalculates %d records and %d events; RMSE %s; event MAE %s\n', ...
    height(data), numel(byDay), num2str(rmse,'%.5f '), num2str(mean(event,1),'%.5f '));
end

function date=daysFromTable(column)
if isdatetime(column)
    date=column;
else
    date=datetime(column,'InputFormat','yyyy-MM-dd');
end
end

function h=point(ax,x,y,style,color)
h=plot(ax,x,y,'LineStyle','none','Marker',style,'MarkerSize',4.5, ...
    'MarkerFaceColor',color,'MarkerEdgeColor',color);
end
