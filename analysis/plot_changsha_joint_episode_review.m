function plot_changsha_joint_episode_review
% Operational workload on the historically evaluated regional alert task.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','joint_optimization','episodes');
scores = readtable(fullfile(folder,'双高事件逐日警报与过程评分.csv'), ...
    'Encoding','UTF-8','TextType','string');
bands = readtable(fullfile(folder,'双高预警日期块区间.csv'), ...
    'Encoding','UTF-8','TextType','string');
type = ["P75","P90"];
curr = scores(scores.model=="season_gate" & scores.scope=="全期" & scores.k==3,:);
bands = bands(bands.model=="season_gate" & bands.k==3,:);
assert(height(curr)==6);
font = '宋体';
roman = 'Times New Roman';
ink = [.10 .14 .17];
grey = [.40 .46 .48];
colors = [.06 .32 .55; .73 .27 .12];
shape = [17.0 8.5];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
clean = onCleanup(@() close(f));
caption(f,[.05 .928 .9 .050],'长沙至少 3 站同日双高的识别表现',font,10.8,ink);

for panel=1:2
    xpos = .115+(panel-1)*.472;
    ax = axes(f,'Position',[xpos .252 .374 .516],'FontName',roman,'FontSize',8.4, ...
        'Box','off','TickDir','out','LineWidth',.60,'XColor',ink,'YColor',ink, ...
        'XLim',[0 20],'XTick',0:5:20,'YLim',[0 105],'YTick',0:20:100);
    hold(ax,'on');
    if panel==2
        yticklabels(ax,{});
    end
    for y=[20 40 60 80 100]
        yline(ax,y,':','Color',[.87 .89 .91],'LineWidth',.55);
    end
    group = sortrows(curr(curr.quantile==type(panel),:),'budget');
    x = 100*group.alert_rate;
    filters = ["recall","precision"];
    for metric=1:2
        table = sortrows(bands(bands.quantile==type(panel) & bands.metric==filters(metric),:),'budget');
        values = 100*group.(filters(metric));
        target = x + (metric-1.5)*.4;
        errorbar(ax,target,values,values-100*table.lo95,100*table.hi95-values,'LineStyle','none', ...
            'Color',colors(metric,:),'CapSize',4,'LineWidth',.85);
        if metric==1
            curve(metric) = plot(ax,target,values,'-o','Color',colors(metric,:), ...
                'MarkerFaceColor',colors(metric,:),'LineWidth',.95,'MarkerSize',4.25);
        else
            curve(metric) = plot(ax,target,values,'--s','Color',colors(metric,:), ...
                'MarkerFaceColor','w','LineWidth',.95,'MarkerSize',4.25);
        end
    end
    titleText = sprintf('(%c)  %s 双高（%d 天）',char(96+panel),type(panel),group.events(1));
    caption(f,[xpos .794 .374 .041],titleText,font,9.4,ink);
    if panel==1
        ylabel(ax,'比率 / %','FontName',font,'FontSize',9);
    end
end
caption(f,[.12 .162 .83 .037],'测试期实际提示日占比 / %',font,9.4,ink);
key = legend(ax,curve,{'召回率','精确率'},'FontName',font,'Orientation','horizontal', ...
    'Box','off','FontSize',8.7,'Color','w');
set(key,'Units','normalized','Position',[.39 .862 .25 .045]);
caption(f,[.048 .084 .902 .040], ...
    '阈值按过去两年的 5%、10%、20% 提示负担设置。误差线为日期块重抽样的 95% 区间。', ...
    font,8.2,grey);
caption(f,[.048 .035 .902 .036], ...
    '结果使用 2020―2024 研究年度的分季模型分数与同日气象。',font,8.2,grey);
stem = fullfile(folder,'长沙同日双高区域事件_警报负担与识别');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function caption(f,position,title,font,size,color)
annotation(f,'textbox',position,'String',title,'FontName',font,'FontSize',size, ...
    'LineStyle','none','Margin',0,'Color',color,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle');
end
