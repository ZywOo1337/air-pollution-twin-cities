function plot_changsha_weather_day_window
% Display the weather-day source comparison and corresponding RH attribution.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','day_ahead','rh_diurnal','alignment');
dayFile = fullfile(folder,'湿度日界线与聚合口径_全方案.csv');
o = detectImportOptions(dayFile,'Encoding','UTF-8');
o = setvartype(o,{'phase','original','aggregate'},'string');
audit = readtable(dayFile,o);
shapFile = fullfile(folder,'model','北京时间日界线_固定窗口湿度归因.csv');
o = detectImportOptions(shapFile,'Encoding','UTF-8');
o = setvartype(o,{'name','window'},'string');
shap = readtable(shapFile,o);
audit = audit(audit.phase=="留出期",:);
assert(all(audit.n==7304));

ink = [.12 .17 .20];
soft = [.48 .52 .55];
colors = [.05 .34 .57; .74 .28 .12; .09 .49 .43; .45 .39 .59; .35 .40 .43];
font = '宋体';
numbers = 'Times New Roman';
f = figure('Visible','off','Color','white','Units','centimeters', ...
    'Position',[0 0 17.8 8.8], 'Renderer','painters');
first = axes(f,'Position',[.105 .24 .355 .62],'NextPlot','add');
fields = ["Day_T2m" "Day_SLP" "Day_BLH" "Day_U10" "Day_V10"];
labels = {'气温','海平面气压','边界层高度','东西风分量','南北风分量'};
lines = gobjects(1,numel(fields));
shape = {'o','s','d','^','v'};
for j = 1:numel(fields)
    t = sortrows(audit(audit.original==fields(j),:),'local_start_hour');
    y = t.MAE ./ t.MAE(t.local_start_hour==0);
    assert(height(t)==25 && numel(y)==25);
    lines(j) = plot(first,t.local_start_hour,y,'LineWidth',1.0,'Color',colors(j,:));
    [low,row] = min(y);
    plot(first,t.local_start_hour(row),low,shape{j},'MarkerSize',4.2, ...
        'MarkerFaceColor',colors(j,:),'MarkerEdgeColor','white','HandleVisibility','off');
end
xline(first,0,':','Color',soft,'HandleVisibility','off');
xline(first,7,'--','Color',soft,'HandleVisibility','off');
first.YScale='log';
first.XLim=[-12.5 12.5];
first.XTick=[-12 -8 -4 0 4 7 12];
first.YLim=[.055 6.5];
first.YTick=[.06 .1 .2 .5 1 2 5];
first.YTickLabel={'0.06','0.10','0.20','0.50','1','2','5'};
ylabel(first,'重算值与原表的 MAE / 00 时起算的 MAE','FontName',font,'FontSize',8.3);
xlabel(first,'相对当天 00:00 的起算时间 / h','FontName',font,'FontSize',8.6);
title(first,'(a) 逐小时重算气象与原表核对','FontName',font,'FontSize',10,'FontWeight','normal');
legend(first,lines,labels,'FontName',font,'FontSize',7.4,'Location','southwest','Box','off');

second = axes(f,'Position',[.62 .24 .345 .62],'NextPlot','add');
models=["raw_reduced" "local_day_00" "source_like_07" "utc_day_08"];
tags={'原表气象','00 时起算','07 时起算','08 时起算'};
for r = 1:numel(models)
    mid=shap.signed_RH_SHAP(shap.name==models(r) & shap.window=="中湿");
    high=shap.signed_RH_SHAP(shap.name==models(r) & shap.window=="高湿");
    assert(isscalar(mid) && isscalar(high));
    plot(second,[high mid],[r r],'-','Color',[.75 .77 .78],'LineWidth',.8);
    a=plot(second,mid,r,'o','MarkerSize',4.7,'MarkerFaceColor',colors(1,:),'MarkerEdgeColor',colors(1,:));
    b=plot(second,high,r,'s','MarkerSize',4.7,'MarkerFaceColor',colors(2,:),'MarkerEdgeColor',colors(2,:));
end
xline(second,0,'--','Color',soft,'HandleVisibility','off');
second.XLim=[-21.5 9.5];
second.XTick=[-20 -15 -10 -5 0 5];
second.YLim=[.4 4.48];
second.YDir='reverse';
second.YTick=1:4;
second.YTickLabel=tags;
xlabel(second,'湿度平均有符号 SHAP / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
title(second,'(b) 扩散较好且 PM_{2.5} 偏低的情景','FontName',font,'FontSize',10,'FontWeight','normal');
key = legend(second,[a b],{'原表中湿窗口','原表高湿窗口'},'FontName',font,'FontSize',7.5, ...
    'Location','southoutside','Box','off','Orientation','horizontal');

set([first second],'Box','off','TickDir','out','LineWidth',.65, ...
    'FontSize',8,'XColor',ink,'YColor',ink,'Layer','top');
first.FontName=numbers;
second.FontName=font;
first.XLabel.FontName=font;
first.YLabel.FontName=font;
first.Title.FontName=font;
second.Position=[.64 .24 .325 .62];
key.Position=[.659 .081 .29 .058];
annotation(f,'textbox',[.095 .014 .864 .071], ...
    'String','2023 年 3 月至 2025 年 2 月。中湿窗口 75.85%–84.81%（722 条），高湿窗口 92.28%–100%（219 条）。', ...
    'FitBoxToText','off','HorizontalAlignment','center','VerticalAlignment','middle', ...
    'EdgeColor','none','FontName',font,'FontSize',7.4,'Color',ink);
out=fullfile(folder,'长沙气象日界线与湿度贡献复核');
exportgraphics(f,[out '.png'],'Resolution',600,'BackgroundColor','white');
exportgraphics(f,[out '.pdf'],'ContentType','vector','BackgroundColor','white');
close(f);
end
