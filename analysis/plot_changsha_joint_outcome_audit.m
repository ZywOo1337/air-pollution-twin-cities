function plot_changsha_joint_outcome_audit
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','joint_outcomes');
source = fullfile(folder,'气象情景与实测双高发生率.csv');
options = detectImportOptions(source,'Encoding','UTF-8');
options = setvartype(options,'period','string');
observed = readtable(source,options);
observed = sortrows(observed(observed.period=="all" & observed.quantile==.75,:),{'vent_good','humid'});
comparison = readtable(fullfile(folder,'同站同季同年标准化_双高率差.csv'), ...
    'Encoding','UTF-8','TextType','string');
comparison = comparison(comparison.quantile==.75 & comparison.factor=="humid",:);
comparison = [sortrows(comparison(comparison.target=="all",:),'level'); ...
              sortrows(comparison(comparison.target=="O3_high",:),'level')];
assert(height(observed)==4 && height(comparison)==4);

font = '宋体';
roman = 'Times New Roman';
ink = [.10 .14 .17];
grey = [.43 .47 .50];
blue = [.08 .33 .56];
orange = [.68 .25 .14];
shape = [18.0 10.1];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
clean = onCleanup(@() close(f));
caption(f,[.07 .942 .86 .036],'长沙不同通风与湿度条件下的 PM_{2.5}–O_{3} 同日双高',font,10.8,ink);
caption(f,[.055 .842 .47 .051],'(a) 同站同日三类偏高事件的占比',font,9.5,ink);
caption(f,[.55 .842 .42 .051],'(b) 较湿组与较干组的双高率差',font,9.5,ink);
left = axes(f,'Position',[.100 .265 .378 .452],'FontName',roman,'FontSize',8.4, ...
    'Box','off','TickDir','out','LineWidth',.58,'YColor',ink,'XColor',ink,'XLim',[.45 4.55]);
rates = 100*[observed.joint,observed.pm_only,observed.o3_only]./observed.n;
bars = bar(left,1:4,rates,.70,'stacked','EdgeColor','w','LineWidth',.35);
bars(1).FaceColor = [0.30 0.15 0.35];
bars(2).FaceColor = [.38 .64 .78];
bars(3).FaceColor = [.86 .52 .34];
set(left,'Box','off','XTick',1:4,'XTickLabel',[], ...
    'YLim',[0 74],'YTick',0:15:60,'TickDir','out','FontName',roman);
left.XAxis.FontName = font;
left.XAxis.FontSize = 8.0;
ylabel(left,'站点日占比 / %','FontName',font,'FontSize',9.1);
hold(left,'on');
air = ["扩散较差","扩散较差","扩散较好","扩散较好"];
wet = ["较干","较湿","较干","较湿"];
for i=1:4
    text(left,i,sum(rates(i,:))+2,sprintf('%.2f%%',rates(i,1)), ...
        'FontName',roman,'FontSize',8.6,'HorizontalAlignment','center','Color',bars(1).FaceColor);
    text(left,i,-3.1,{char(air(i)),char(wet(i))},'FontName',font,'FontSize',8.0, ...
        'HorizontalAlignment','center','VerticalAlignment','top','Clipping','off','Color',ink);
end
key = legend(left,bars,{'双高','仅 PM_{2.5} 偏高','仅 O_{3} 偏高'}, ...
    'FontName',font,'Orientation','horizontal','Box','off','FontSize',7.9);
set(key,'Units','normalized','Position',[.108 .755 .359 .042]);

right = axes(f,'Position',[.698 .265 .27 .480],'FontName',roman,'FontSize',8.5, ...
    'Box','off','TickDir','out','LineWidth',.58,'YColor','none','XColor',ink,'YLim',[.55 4.45],'YTick',[]);
rowOrder = 1:4;
textLabels = ["全部 · 扩散较差","全部 · 扩散较好","O_{3} 偏高 · 扩散较差","O_{3} 偏高 · 扩散较好"];
low = 100*comparison.lo95;
high = 100*comparison.hi95;
step = 10;
minimum = step*floor(min(low)/step);
maximum = max(step,step*ceil(max(high)/step));
set(right,'XLim',[minimum maximum],'XTick',minimum:step:maximum,'XTickLabelRotation',0);
hold(right,'on');
xline(right,0,'--','Color',grey,'LineWidth',.65);
yline(right,2.5,':','Color',[.87 .89 .9],'LineWidth',.65);
for j=1:4
    i = rowOrder(j);
    y = 5-j;
    if j<=2
        col = blue;
        marker = 'o';
    else
        col = orange;
        marker = 's';
    end
    plot(right,[low(i) high(i)],[y y],'-','Color',col,'LineWidth',.9);
    for x = [low(i),high(i)]
        plot(right,[x x],y+[-.065 .065],'-','Color',col,'LineWidth',.9);
    end
    plot(right,100*comparison.difference(i),y,marker,'MarkerSize',4.5,'MarkerFaceColor',col,'Color',col);
    text(right,minimum-.3,y,textLabels(j),'FontName',font,'FontSize',8.1, ...
        'HorizontalAlignment','right','VerticalAlignment','middle','Clipping','off','Color',ink);
end
xlabel(right,'较湿组减较干组 / 百分点','FontName',font,'FontSize',8.7);
caption(f,[.035 .109 .93 .039], ...
    '偏高按各站各季训练期第 75 百分位定义。柱顶标注双高占比，柱内另含两类单污染物偏高记录。', ...
    font,8,grey);
caption(f,[.035 .058 .93 .039], ...
    '右图按同站、同季、同研究年标准化，横线为按 14 日日期块重抽样的 95% 区间。',font,8,grey);
stem = fullfile(folder,'长沙同站同日双高_通风与湿度条件');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function caption(f,position,title,font,size,color)
annotation(f,'textbox',position,'String',title,'FontName',font,'FontSize',size, ...
    'LineStyle','none','Margin',0,'Color',color,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle');
end
