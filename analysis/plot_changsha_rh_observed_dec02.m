function plot_changsha_rh_observed_dec02(folder,outputStem)
% Contrast the scenario subset with all better-dispersion records.
[stateEstimate,stateInterval,statePairs] = read_estimates(folder);
[pooledEstimate,pooledInterval,pooledPairs] = read_estimates(fullfile(folder,'all_better_dispersion'));
estimate = [stateEstimate pooledEstimate];
interval = [stateInterval; pooledInterval];
limits = [min([0;estimate(:);interval(:)]),max([0;estimate(:);interval(:)])];
step = 10;
ticks = floor(limits(1)/step)*step:step:ceil(limits(2)/step)*step;
axisLimits = [ticks(1),ticks(end)]+[-.18 .18]*step;
fontCJK = '宋体';
fontLatin = 'Times New Roman';
ink = [.13 .16 .18];
grey = [.44 .46 .49];
blue = [.06 .31 .51];
shape = [18.8 8.1];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup = onCleanup(@() close(f));

label(f,[.035 .907 .93 .045],'扩散较好条件下两湿度窗口的实测 PM_{2.5} 差异',fontCJK,10.4,ink);
label(f,[.035 .850 .93 .046], ...
    '原表湿度窗口为 75.85%–84.81% 和 92.28%–100.20%',fontCJK,8.4,grey);

yLimits = [.50 3.52];
y = [3 2 1];
panelX = [.199 .594];
bottom = .265;
width = .256;
frameHeight = .483;
titles = ["(a) PM_{2.5} 偏低情景", "(b) 全部扩散较好样本"];
for m = 1:2
    a = axes(f,'Position',[panelX(m) bottom width frameHeight],'FontName',fontLatin, ...
        'FontSize',8.5,'XColor',ink,'YColor','none','Box','off','TickDir','out','LineWidth',.62);
    xlim(a,axisLimits);
    ylim(a,yLimits);
    set(a,'YTick',[],'XTick',ticks);
    hold(a,'on');
    for boundary = [1.5 2.5]
        yline(a,boundary,'-','Color',[.89 .90 .91],'LineWidth',.55);
    end
    xline(a,0,'--','Color',grey,'LineWidth',.72);
    line(a,interval(m,:),[1 1],'Color',blue,'LineWidth',1);
    for endpoint = interval(m,:)
        line(a,[endpoint endpoint],1+[-.07 .07],'Color',blue,'LineWidth',.85);
    end
    plot(a,estimate(1,m),y(1),'o','MarkerSize',4.8,'MarkerFaceColor','w','MarkerEdgeColor',grey,'LineWidth',.9);
    plot(a,estimate(2,m),y(2),'s','MarkerSize',4.8,'MarkerFaceColor','w','MarkerEdgeColor',blue,'LineWidth',.9);
    plot(a,estimate(3,m),y(3),'d','MarkerSize',5.0,'MarkerFaceColor',blue,'MarkerEdgeColor',blue,'LineWidth',.9);
    label(f,[panelX(m) .772 width+.09 .048],titles(m),fontCJK,9.2,ink);
    numbers = axes(f,'Position',[panelX(m)+width+.009 bottom .126 frameHeight], ...
        'Visible','off','XLim',[0 1],'YLim',yLimits);
    for i = 1:3
        text(numbers,.020,y(i),sprintf('%+.2f',estimate(i,m)),'FontName',fontLatin,'FontSize',8.9,'Color',ink);
    end
    text(numbers,.020,y(3)-.23,sprintf('[%.2f, %.2f]',interval(m,:)), ...
        'FontName',fontLatin,'FontSize',7.6,'Color',grey);
end

rows = axes(f,'Position',[.025 bottom .161 frameHeight],'Visible','off','XLim',[0 1],'YLim',yLimits);
names = ["窗口直接对照", "同站同季匹配", "协变量调整"];
for i = 1:3
    text(rows,.98,y(i),names(i),'HorizontalAlignment','right','FontName',fontCJK, ...
        'FontSize',8.9,'Color',ink);
end

label(f,[.195 .110 .78 .055],'实测 PM_{2.5} 差值（高湿减中湿，原表尺度）',fontCJK,8.9,ink);
note = sprintf('两组匹配分别含 %d 和 %d 对。横线为协变量调整值按 14 日块聚类计算的 95%% 区间。', ...
    statePairs,pooledPairs);
label(f,[.03 .020 .94 .049],note,fontCJK,8,grey);

outputStem = string(outputStem);
print(f,outputStem+".png",'-dpng','-r600');
% Retain the figure's white paper margin during the vector export.
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,outputStem+".pdf",'ContentType','vector','BackgroundColor','white');
end

function [estimate,interval,pairs] = read_estimates(folder)
options = {'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve'};
sample = readtable(fullfile(folder,'实测PM_固定湿度窗口样本.csv'),options{:});
matches = readtable(fullfile(folder,'实测PM_固定窗口匹配汇总.csv'),options{:});
adjustment = readtable(fullfile(folder,'实测PM_协变量调整关联.csv'),options{:});
sample = sortrows(sample(sample.season=="合计" & sample.study_year=="合计",:),'rh_high');
matches = matches(matches.comparison=="固定窗口_主匹配",:);
adjustment = adjustment(adjustment.comparison=="固定窗口" & adjustment.block_days==14,:);
assert(isequal(sample.rh_high,[0;1]) && height(matches)==1 && height(adjustment)==1, ...
    'Missing or ambiguous primary observations.');
estimate = [diff(sample.pm_row_mean); matches.difference_mean; adjustment.estimate_high_minus_mid];
interval = [adjustment.ci_low adjustment.ci_high];
pairs = matches.pairs;
assert(all(isfinite([estimate;interval'])) && interval(1)<=interval(2),'Missing or reversed estimates.');
end

function label(f,position,caption,font,fontSize,color)
annotation(f,'textbox',position,'String',caption,'FontName',font,'FontSize',fontSize, ...
    'EdgeColor','none','Margin',0,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle','Color',color);
end
