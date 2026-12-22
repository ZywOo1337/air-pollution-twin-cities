function plot_changsha_paired_rh_solar
% Plot paired absolute SHAP values over the observed humidity range.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_four_states_threshold_20261130','paired_rh_solar');
file = fullfile(folder,'四情景_同站点日配对贡献.csv');
allRows = readtable(file,'Encoding','UTF-8','TextType','string');
allRows = allRows(allRows.period=="holdout" & allRows.scheme=="RH10",:);
assert(height(allRows)==80);
visible = allRows(allRows.supported==1,:);
present = [min(visible.low),max(visible.high)];
colors = [.06 .31 .52; .74 .25 .12];
names = ["扩散较好，PM_{2.5} 偏高","扩散较好，PM_{2.5} 偏低", ...
         "扩散较差，PM_{2.5} 偏高","扩散较差，PM_{2.5} 偏低"];
panelCodes = 'abcd';
cjk = '宋体';
roman = 'Times New Roman';
ink = [.11 .15 .18];
grey = [.37 .42 .45];
outputNames = ["长沙四情景_湿度与辐射配对贡献_统一模型", ...
               "长沙四情景_湿度与辐射配对贡献_分情景模型"];
modelLabels = ["全情景统一 XGBoost","四情景分别训练的 XGBoost"];
shape = [17.6 12.0];

for model = 1:2
    fitShown = visible(visible.model==model,:);
    maximum = max([fitShown.rh; fitShown.solar]);
    assert(isfinite(maximum) && maximum>0);
    step = max(1,ceil(maximum/5));
    limits = [0,ceil(maximum/step)*step];
    figureHandle = figure('Visible','off','Color','w','Units','centimeters', ...
        'Position',[2 2 shape],'PaperUnits','centimeters','PaperSize',shape, ...
        'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
    cleanup = onCleanup(@() close(figureHandle));
    modelRows = allRows(allRows.model==model,:);
    for state = 1:4
        y = .562 - .380*floor((state-1)/2);
        x = .133 + .452*mod(state-1,2);
        axesHandle = axes(figureHandle,'Position',[x y .366 .278],'FontName',roman, ...
            'FontSize',8.6,'Box','off','TickDir','out','LineWidth',.63,'Layer','top', ...
            'XColor',ink,'YColor',ink,'XLim',present,'YLim',limits, ...
            'XTick',ceil(present(1)/10)*10:10:present(2),'YTick',0:step:limits(2));
        hold(axesHandle,'on');
        if state<=2
            xticklabels(axesHandle,[]);
        end
        if mod(state,2)==0
            yticklabels(axesHandle,[]);
        end
        yline(axesHandle,limits(2)/2,':','Color',[.85 .86 .87],'LineWidth',.6);
        stateRows = sortrows(modelRows(modelRows.state==state,:),'bin');
        shown = stateRows.supported==1;
        means = [stateRows.rh,stateRows.solar];
        means(~shown,:) = NaN;
        binCenter = (stateRows.low+stateRows.high)/2;
        plot(axesHandle,binCenter,means(:,1),'-o','Color',colors(1,:), ...
            'MarkerFaceColor',colors(1,:),'LineWidth',1.05,'MarkerSize',3.5);
        plot(axesHandle,binCenter,means(:,2),'--s','Color',colors(2,:), ...
            'MarkerFaceColor','w','LineWidth',1.05,'MarkerSize',3.7);
        lineTitle = sprintf('(%s)  %s',panelCodes(state),names(state));
        label(figureHandle,[x y+.285 .366 .038],lineTitle,cjk,9.2,ink);
    end
    label(figureHandle,[.12 .945 .82 .032],modelLabels(model),cjk,10.2,ink);
    key = axes(figureHandle,'Position',[.25 .899 .50 .035], ...
        'Visible','off','XLim',[0 1],'YLim',[0 1]);
    hold(key,'on');
    plot(key,[.03 .17],[.5 .5],'-','Color',colors(1,:),'LineWidth',1.05);
    plot(key,.10,.5,'o','Color',colors(1,:),'MarkerFaceColor',colors(1,:),'MarkerSize',3.5);
    text(key,.20,.5,'相对湿度','FontName',cjk,'FontSize',8.8,'Color',ink,'VerticalAlignment','middle');
    plot(key,[.54 .68],[.5 .5],'--','Color',colors(2,:),'LineWidth',1.05);
    plot(key,.61,.5,'s','Color',colors(2,:),'MarkerFaceColor','w','MarkerSize',3.7);
    text(key,.71,.5,'太阳辐射','FontName',cjk,'FontSize',8.8,'Color',ink,'VerticalAlignment','middle');
    label(figureHandle,[.15 .089 .78 .031],'相对湿度 / %',cjk,9.5,ink);
    ylabelBox = axes(figureHandle,'Position',[.017 .45 .04 .025],'Visible','off');
    text(ylabelBox,.5,.5,'平均绝对 SHAP 值（PM_{2.5} 原表尺度）', ...
        'FontName',cjk,'FontSize',9.5,'Color',ink,'HorizontalAlignment','center', ...
        'VerticalAlignment','middle','Rotation',90);
    label(figureHandle,[.06 .027 .91 .036], ...
        '两条折线使用同一批站点日。点位于湿度分箱中点，样本不足的分箱留空。',cjk,8.1,grey);
    fileStem = fullfile(folder,outputNames(model));
    print(figureHandle,fileStem+".png",'-dpng','-r600');
    exportgraphics(figureHandle,fileStem+".pdf",'ContentType','vector','BackgroundColor','white');
    clear cleanup
end
end

function label(figureHandle,position,title,font,size,color)
annotation(figureHandle,'textbox',position,'String',title,'FontName',font,'FontSize',size, ...
    'LineStyle','none','Margin',0,'Color',color,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle');
end
