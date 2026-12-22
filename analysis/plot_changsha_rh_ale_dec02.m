function plot_changsha_rh_ale_dec02(refitted)
% Plot paired local ALE increments around the prior relative-humidity SHAP crossing.
if nargin < 1
    refitted = false;
end
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_four_states_threshold_20261130','followup_dec02','ale');
if refitted
    data = readtable(fullfile(folder,'情景2_88.55附近ALE_重训区间.csv'), ...
        'Encoding','UTF-8','TextType','string');
    data = data(data.measure=="increment",:);
    data = renamevars(data,{'mean','lo95','hi95','n','dates'}, ...
        {'local_delta','local_q025','local_q975','row_count','date_count'});
    assert(all(data.valid_refits>0 & data.valid_refits<=100));
    note = '点为区间端点间的预测局部变化，竖线为 100 次日期块重训得到的 95% 区间。';
    stem = fullfile(folder,'长沙情景2_相对湿度ALE局部增量_重训区间');
else
    data = readtable(fullfile(folder,'情景2_88.55附近ALE增量.csv'), ...
        'Encoding','UTF-8','TextType','string');
    data = data(data.sensitivity=="only_0_to_100",:);
    assert(all(data.valid_local_draws(data.rh_hi_pct<=95)==2000));
    note = '点为区间端点间的预测局部变化，竖线为固定模型下日期块重抽样的 95% 区间。';
    stem = fullfile(folder,'长沙情景2_相对湿度ALE局部增量');
end
windows = [85 88.55; 88.55 92; 88.55 95];
modelID = ["pooled","state2"];
estimates = nan(3,3,2);
nRows = zeros(3,1);
nDays = zeros(3,1);
for i = 1:3
    for m = 1:2
        row = data(data.model==modelID(m) & data.rh_lo_pct==windows(i,1) ...
            & data.rh_hi_pct==windows(i,2),:);
        assert(height(row)==1);
        estimates(i,:,m) = [row.local_delta,row.local_q025,row.local_q975];
        nRows(i) = row.row_count;
        nDays(i) = row.date_count;
    end
end
assert(all(isfinite(estimates),'all'));
assert(all(estimates(:,2,:)<=estimates(:,3,:),'all'));

lim = [min(0,min(estimates,[],'all')), max(0,max(estimates,[],'all'))];
tickGuess = max(.1,diff(lim)/4);
magnitude = 10^floor(log10(tickGuess));
choices = [1 2 2.5 5 10]*magnitude;
step = choices(find(choices>=tickGuess,1));
ticks = floor(lim(1)/step)*step : step : ceil(lim(2)/step)*step;
yLimits = [ticks(1), ticks(end)+.40*step];

fontCJK = '宋体';
fontLatin = 'Times New Roman';
ink = [.12 .16 .19];
colors = [.06 .32 .53; .70 .27 .10];
markers = 'os';
shape = [15.8 8.9];
fig = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual', ...
    'PaperPosition',[0 0 shape]);
cleanup = onCleanup(@() close(fig));
ax = axes(fig,'Position',[.125 .27 .835 .56],'FontName',fontLatin,'FontSize',9.3, ...
    'Box','off','Layer','top','TickDir','out','TickLength',[.008 .008],'LineWidth',.65, ...
    'XColor',ink,'YColor',ink,'XLim',[.52 3.48],'YLim',yLimits,'YTick',ticks, ...
    'XTick',1:3,'XTickLabel',{'85.00–88.55','88.55–92.00','88.55–95.00'});
hold(ax,'on');
yline(ax,0,'--','Color',[.47 .51 .54],'LineWidth',.8,'HandleVisibility','off');

points = gobjects(1,2);
for m = 1:2
    x = (1:3)' + (m - 1.5)*.23;
    y = estimates(:,1,m);
    for i = 1:3
        endpoints = estimates(i,2:3,m);
        plot(ax,[x(i) x(i)],endpoints,'Color',colors(m,:),'LineWidth',1.05);
        for endpoint = endpoints
            plot(ax,x(i)+[-.038 .038],[endpoint endpoint], ...
                'Color',colors(m,:),'LineWidth',1.05);
        end
    end
    points(m) = plot(ax,x,y,'LineStyle','none','Marker',markers(m),'Color',colors(m,:), ...
        'MarkerFaceColor',colors(m,:),'MarkerSize',5.5);
end
for i = 1:3
    label = sprintf('%d 条站点日 / %d 天',nRows(i),nDays(i));
    text(ax,i,yLimits(2)-.07*step,label,'FontName',fontCJK,'FontSize',8.1,'Color',[.40 .43 .45], ...
        'HorizontalAlignment','center','VerticalAlignment','top');
end
xlabel(ax,'相对湿度区间 / %','FontName',fontCJK,'FontSize',9.6);
ylabel(ax,'PM_{2.5} 预测局部变化（原表尺度）','FontName',fontCJK,'FontSize',9.6);
annotation(fig,'textbox',[.11 .923 .84 .055],'String','扩散较好、PM_{2.5} 偏低情景的相对湿度 ALE', ...
    'FontName',fontCJK,'FontSize',11,'LineStyle','none','Margin',0, ...
    'VerticalAlignment','middle','HorizontalAlignment','center','Color',ink);
lg = legend(ax,points,{'统一 XGBoost','情景 2 XGBoost'},'FontName',fontCJK, ...
    'FontSize',9,'Orientation','horizontal','Box','off');
set(lg,'Units','normalized','Position',[.288 .852 .47 .045]);
annotation(fig,'textbox',[.10 .041 .86 .078], ...
    'String',{note, ...
              '仅使用相对湿度处于 0%–100% 的留出期记录，区间按预先估计的 SHAP 过零点划分。'}, ...
    'FontName',fontCJK,'FontSize',7.9,'LineStyle','none','Margin',0, ...
    'VerticalAlignment','middle','HorizontalAlignment','center','Color',ink);

print(fig,[stem '.png'],'-dpng','-r600');
exportgraphics(fig,[stem '.pdf'],'ContentType','vector');
end
