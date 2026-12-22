function plot_changsha_calendar_concentration_replay
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','day_ahead','calendar_concentration');
scores = import(folder,'北京时间自然日_PM模型性能.csv',{'cohort','model'});
diff = import(folder,'北京时间自然日_配对14日块RMSE区间.csv',{'cohort','model','baseline'});
tune = import(folder,'北京时间自然日_选参.csv',{'model'});
pred = import(folder,'北京时间自然日_逐站点日预测.csv',{});

allowed = ["natural_weather_lags_no_day0_o3","natural_weather_pm_o3_lags","lag_anchor_xgb"];
tune = tune(strcmpi(string(tune.selected),"true") & ismember(tune.model,allowed),:);
assert(height(tune)==numel(allowed));
[~,i] = min(tune.inner_RMSE_mean);
name = tune.model(i);
labels = ["当日气象与历史污染物 XGBoost", "当日气象、O_{3} 与历史污染物 XGBoost", ...
    "历史污染物岭回归＋当日气象、O_{3} 等变量的 XGBoost 残差"];
score = scores(scores.model==name & scores.cohort=="all",:);
assert(height(score)==1 && score.n==height(pred));

font = '宋体';
latin = 'Times New Roman';
ink = [.15 .18 .21];
grey = [.37 .41 .45];
light = [.89 .91 .92];
blue = [.14 .37 .58];
burnt = [.66 .26 .12];
sheet = [18.3 10.9];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPositionMode','manual','PaperPosition',[0 0 sheet]);
protect = onCleanup(@() close(f));
heading(f,[.07 .905 .41 .053],'(a) 观测浓度与模型估计',font,9.9,ink);
heading(f,[.54 .905 .40 .053],'(b) 模型估计误差的配对比较',font,9.9,ink);

a = axes(f,'Position',[.079 .313 .315 .549]);
set(a,'FontName',latin,'FontSize',8.1,'TickDir','out','LineWidth',.64,'Box','off','XColor',ink,'YColor',ink);
hold(a,'on');
y = pred.(char(name));
axisMax = 50 * ceil(max([pred.CPM; y]) / 50);
edges = linspace(0,axisMax,51);
[count,~,~,ix,iy] = histcounts2(pred.CPM,y,edges,edges);
local = count(sub2ind(size(count),ix,iy));
[ordered,ix] = sort(local);
scatter(a,pred.CPM(ix),y(ix),5,log10(ordered),'filled','MarkerEdgeColor','none');
plot(a,[0 axisMax],[0 axisMax],'--','Color',grey,'LineWidth',.78);
c = [0 .82 .89 .94; .30 .53 .72 .84; .62 .26 .51 .68; 1 .04 .23 .40];
colormap(a,interp1(c(:,1),c(:,2:end),linspace(0,1,256)));
maxCount = max(ordered);
clim(a,[0 log10(maxCount)]);
colorTicks = [1 3 10 30 100 300 1000 3000];
colorTicks = colorTicks(colorTicks<=maxCount);
cb = colorbar(a,'Position',[.41 .424 .012 .38]);
cb.Ticks = log10(colorTicks);
cb.TickLabels = string(colorTicks);
cb.FontName = latin;
cb.FontSize = 7.0;
cb.Color = grey;
annotation(f,'textbox',[.399 .814 .075 .035],'String','每格样本数','Color',grey, ...
    'LineStyle','none','Margin',0,'FontName',font,'FontSize',6.7,'HorizontalAlignment','left');
axis(a,'square');
xlim(a,[0 axisMax]); ylim(a,[0 axisMax]);
ticks = 0:100:axisMax;
set(a,'XTick',ticks,'YTick',ticks);
xlabel(a,'观测 PM_{2.5}（原表尺度）','FontName',font,'FontSize',8.4);
ylabel(a,'估计 PM_{2.5}（原表尺度）','FontName',font,'FontSize',8.4);
text(a,.055,.963,sprintf('n = %s\nR^2 = %.3f\nRMSE = %.2f\nMAE = %.2f', ...
    number_with_separator(score.n),score.R2,score.RMSE,score.MAE), ...
    'Units','normalized','FontName',latin,'FontSize',8.2,'Color',ink,'VerticalAlignment','top');

b = axes(f,'Position',[.63 .317 .315 .534], ...
    'FontName',latin,'FontSize',8.1,'TickDir','out','LineWidth',.64,'Box','off','XColor',ink, ...
    'YColor','none','YTick',[],'YLim',[.5 4.5]);
hold(b,'on');
groups = ["all","high_pm_p95","rapid_rise","rapid_fall"];
groupsZh = ["全部","高浓度","骤升","骤降"];
references = ["persistence_d1","natural_weather_o3"];
display = diff(diff.model==name & ismember(diff.cohort,groups) & ismember(diff.baseline,references),:);
assert(height(display)==numel(groups)*numel(references));
range = [min(display.lo95) max(display.hi95)];
unit = 5;
range = [min(-unit,floor((range(1)-.05*diffspan(range))/unit)*unit) ...
    max(unit,ceil((range(2)+.05*diffspan(range))/unit)*unit)];
xlim(b,range);
xticks(b,range(1):max(unit,round(diffspan(range)/5/unit)*unit):range(2));
for yy=1.5:3.5
    yline(b,yy,':','Color',light,'LineWidth',.62);
end
xline(b,0,'--','Color',grey,'LineWidth',.69);
step = diffspan(range);
for j=1:numel(groups)
    yy = numel(groups)+1-j;
    row = display(display.cohort==groups(j),:);
    text(b,range(1)-.035*step,yy+.065,groupsZh(j),'HorizontalAlignment','right','VerticalAlignment','middle', ...
        'Color',ink,'FontName',font,'FontSize',8.4,'Clipping','off');
    text(b,range(1)-.035*step,yy-.135,['n = ' number_with_separator(row.n(1))], ...
        'HorizontalAlignment','right','VerticalAlignment','middle','Color',grey,'FontName',latin,'FontSize',7.45,'Clipping','off');
    colors = [blue;burnt];
    marks = {'o','d'};
    for k=1:numel(references)
        val = row(row.baseline==references(k),:);
        y_coord = yy+.118*(3-2*k);
        plot(b,[val.lo95 val.hi95],[y_coord y_coord],'-','Color',colors(k,:),'LineWidth',.96);
        plot(b,val.delta_RMSE,y_coord,marks{k},'Color',colors(k,:),'MarkerFaceColor',colors(k,:),'MarkerSize',4);
    end
end
xlabel(b,'RMSE 差值（模型减对照，原表尺度）','FontName',font,'FontSize',8.4);
legend_ax = axes(f,'Position',[.544 .181 .41 .04],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(legend_ax,'on');
plot(legend_ax,[.035 .12],[.49 .49],'-','Color',blue,'LineWidth',.95);
plot(legend_ax,.0775,.49,'o','Color',blue,'MarkerFaceColor',blue,'MarkerSize',3.7);
text(legend_ax,.147,.49,'前一日 PM_{2.5}','FontName',font,'FontSize',8,'Color',ink,'VerticalAlignment','middle');
plot(legend_ax,[.502 .587],[.49 .49],'-','Color',burnt,'LineWidth',.95);
plot(legend_ax,.5445,.49,'d','Color',burnt,'MarkerFaceColor',burnt,'MarkerSize',3.7);
text(legend_ax,.61,.49,'当日气象＋O_{3}','FontName',font,'FontSize',8,'Color',ink,'VerticalAlignment','middle');

heading(f,[.049 .126 .90 .036], ...
    sprintf('长沙 10 站，2023 年 3 月至 2025 年 2 月。所示模型为%s。', labels(allowed==name)),font,7.55,grey);
heading(f,[.049 .092 .90 .036], ...
    '模型根据 2021、2022 研究年的验证误差选定。气象按北京时间自然日汇总，历史污染物取前 1-3 天。',font,7.55,grey);
heading(f,[.049 .058 .90 .036], ...
    '高浓度为站点×季节历史 P95 及以上，骤升与骤降分别超过或低于历史日变化的 P90 与 P10。',font,7.55,grey);
heading(f,[.049 .024 .90 .036],'横线为配对 14 日日期块 95% 区间。',font,7.55,grey);
stem = fullfile(folder,'长沙北京时间自然日_PM估计密度与配对误差');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function value = import(folder,file,columns)
path = fullfile(folder,file);
options = detectImportOptions(path,'Encoding','UTF-8');
if ~isempty(columns)
    options = setvartype(options,columns,'string');
end
value = readtable(path,options);
end

function out = number_with_separator(x)
out = regexprep(num2str(x),'\d(?=(\d{3})+$)','$0,');
end

function span = diffspan(range)
span = range(2)-range(1);
end

function heading(f,position,content,font,size,c)
annotation(f,'textbox',position,'String',content,'LineStyle','none','Margin',0, ...
    'FontName',font,'FontSize',size,'Color',c,'HorizontalAlignment','center','VerticalAlignment','middle');
end
