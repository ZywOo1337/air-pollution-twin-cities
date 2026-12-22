function plot_changsha_rh_decomposition_dec02(sourceCsv, outputStem)
% Plot signed humidity SHAP and its components for two fits and two windows.
% IDs: model 1 pooled, 2 scenario-specific; component 1 total, 2 diagonal,
% 3 off-diagonal sum; window 1 moderate, 2 high; physical_only 1 excludes RH>100%.
windowLabels = ["中湿窗（75.85%–84.81%）", "高湿窗（92.28%–100.00%）"];
data = readtable(sourceCsv,'Encoding','UTF-8','TextType','string', ...
    'VariableNamingRule','preserve');
data = data(data.physical_only==1,:);
sampleCounts = sortrows(data(data.model==1 & data.component==1,{'window','n','dates'}),'window');
values = nan(3,2,2,3);
for m = 1:2
    for c = 1:3
        for w = 1:2
            row = data(data.model==m & data.component==c & data.window==w,:);
            assert(height(row)==1,'Expected one row for model %d, component %d, window %d.',m,c,w);
            values(c,w,m,:) = reshape([row.mean, row.lo95, row.hi95],1,1,1,3);
        end
    end
end
assert(all(isfinite(values),'all'),'Cannot plot missing estimates or intervals.');
assert(all(values(:,:,:,2)<=values(:,:,:,3),'all'),'Interval endpoints are reversed.');

limits = [min(0,min(values,[],'all')), max(0,max(values,[],'all'))];
tickGuess = max(.1,diff(limits)/5);
tickMagnitude = 10^floor(log10(tickGuess));
tickChoices = [1 2 2.5 5 10]*tickMagnitude;
tickStep = tickChoices(find(tickChoices>=tickGuess,1));
ticks = floor(limits(1)/tickStep)*tickStep : tickStep : ceil(limits(2)/tickStep)*tickStep;
axisLimits = [ticks(1), ticks(end)] + [-.18 .18]*tickStep;

fontCJK = '宋体';
fontLatin = 'Times New Roman';
ink = [.13 .16 .18];
grey = [.47 .49 .51];
palette = [.06 .31 .51; .69 .27 .13];
markers = 'os';
shape = [18.8 8.3];
figureHandle = figure('Visible','off','Color','w','Units','centimeters', ...
    'Position',[2 2 shape],'PaperUnits','centimeters','PaperSize',shape, ...
    'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup = onCleanup(@() close(figureHandle));
panelX = [.217 .606];
panelWidth = .346;
panelY = .257;
panelHeight = .495;
panelNames = ["(a) 全情景统一模型", "(b) 情景内模型"];
rowLabels = ["湿度总贡献", "湿度主效应", "湿度交互项合计"];
rowY = [3 2 1];
yLimits = [.53 3.48];
offsets = [.135 -.135];

label(figureHandle,[.05 .906 .90 .04], ...
    '扩散较好、PM_{2.5} 偏低情景中的相对湿度贡献',fontCJK,10.4,ink);

for m = 1:2
    panel = axes(figureHandle,'Position',[panelX(m) panelY panelWidth panelHeight], ...
        'FontName',fontLatin,'FontSize',8.5,'Box','off','TickDir','out', ...
        'LineWidth',.62,'XColor',ink,'YColor','none','Layer','top');
    hold(panel,'on');
    xlim(panel,axisLimits);
    ylim(panel,yLimits);
    set(panel,'XTick',ticks,'YTick',[]);
    for boundary = [1.5 2.5]
        yline(panel,boundary,'-','Color',[.89 .90 .91],'LineWidth',.55);
    end
    xline(panel,0,'--','Color',grey,'LineWidth',.75);
    for w = 1:2
        for c = 1:3
            y = rowY(c) + offsets(w);
            center = values(c,w,m,1);
            low = values(c,w,m,2);
            high = values(c,w,m,3);
            color = palette(w,:);
            line(panel,[low high],[y y],'Color',color,'LineWidth',.95);
            line(panel,[low low],y+[-.047 .047],'Color',color,'LineWidth',.8);
            line(panel,[high high],y+[-.047 .047],'Color',color,'LineWidth',.8);
            plot(panel,center,y,markers(w),'MarkerSize',4.45,'MarkerFaceColor',color, ...
                'MarkerEdgeColor',color,'LineStyle','none');
        end
    end
    label(figureHandle,[panelX(m) .784 panelWidth .05],panelNames(m),fontCJK,9.3,ink);
end

rows = axes(figureHandle,'Position',[.036 panelY .165 panelHeight], ...
    'Visible','off','XLim',[0 1],'YLim',yLimits);
for c = 1:3
    text(rows,.99,rowY(c),rowLabels(c),'FontName',fontCJK,'FontSize',8.9, ...
        'Color',ink,'HorizontalAlignment','right','VerticalAlignment','middle');
end

key = axes(figureHandle,'Position',[.249 .850 .61 .046], ...
    'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(key,'on');
for w = 1:2
    x = .035 + .50*(w-1);
    color = palette(w,:);
    plot(key,x,.51,markers(w),'MarkerSize',4.45,'MarkerFaceColor',color, ...
        'MarkerEdgeColor',color,'LineStyle','none','Clipping','off');
    text(key,x+.045,.50,windowLabels(w),'FontName',fontCJK,'FontSize',8.4, ...
        'Color',ink,'VerticalAlignment','middle');
end

label(figureHandle,[.216 .112 .737 .057], ...
    '平均 SHAP 值（PM_{2.5} 原表尺度）',fontCJK,9.2,ink);
note = sprintf('中湿 %d 条（%d 日），高湿 %d 条（%d 日）。横线为日期块重抽样的 95%% 区间。', ...
    sampleCounts.n(1),sampleCounts.dates(1),sampleCounts.n(2),sampleCounts.dates(2));
label(figureHandle,[.045 .020 .91 .056],note,fontCJK,8.2,grey);
outputStem = string(outputStem);
print(figureHandle,outputStem+".png",'-dpng','-r600');
% Retain the figure's white paper margin during the vector export.
annotation(figureHandle,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(figureHandle,outputStem+".pdf",'ContentType','vector','BackgroundColor','white');
end

function label(f,position,caption,font,fontSize,color)
annotation(f,'textbox',position,'String',caption,'FontName',font,'FontSize',fontSize, ...
    'EdgeColor','none','Margin',0,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle','Color',color);
end
