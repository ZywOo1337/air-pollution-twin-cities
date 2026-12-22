function plot_changsha_joint_lag_optimization
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','joint_optimization','yesterday');
main = readCsv(folder,'前期污染_同样本识别性能.csv',{'period','model'});
increase = readCsv(folder,'前期污染_AP增益区间.csv',{'baseline'});
ablation = readCsv(folder,'既往浓度消融_AP.csv',{'period','method'});
history = readCsv(folder,'既往浓度消融_日期块AP差.csv',{'method'});
years = 2018:2024;
qs = [.75 .90];
font = '宋体';
ink = [.10 .14 .19];
grey = [.44 .48 .52];
palette = [.10 .35 .57; .25 .56 .44; .69 .26 .12];
markers = 'os^';
sizeCM = [18.1 11.1];
f = figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 sizeCM], ...
    'PaperUnits','centimeters','PaperSize',sizeCM,'PaperPositionMode','manual', ...
    'PaperPosition',[0 0 sizeCM]);
guard = onCleanup(@() close(f));
caption(f,[.08 .944 .84 .032],'前期污染观测对长沙同站同日双高识别的增益',font,10.7,ink);
legendAx = axes(f,'Position',[.177 .876 .705 .04],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(legendAx,'on');
groupNames = ["原分季气象模型","仅前两日污染浓度","气象与前两日污染浓度"];
for k=1:3
    x = .034+(k-1)*.315;
    plot(legendAx,x+[-.022 .050],[.5 .5],'-','Color',palette(k,:),'LineWidth',1.05);
    plot(legendAx,x+.013,.5,markers(k),'Color',palette(k,:),'MarkerFaceColor',palette(k,:),'MarkerSize',3.6);
    text(legendAx,x+.070,.5,groupNames(k),'FontName',font,'FontSize',8.4, ...
        'VerticalAlignment','middle','Color',ink);
end
layout = 'abcd';
for q=1:2
    y = .541-.367*(q-1);
    vals = nan(numel(years),3);
    for k=1:numel(years)
        p = string(years(k));
        vals(k,1) = main.AP(main.quantile==qs(q) & main.period==p & main.model=="season_continuous");
        vals(k,2) = ablation.AP(ablation.quantile==qs(q) & ablation.period==p & ablation.method=="history_only");
        vals(k,3) = main.AP(main.quantile==qs(q) & main.period==p & main.model=="weather_yesterday");
    end
    maxY = ceil(max(vals,[],'all')/0.2)*.2;
    caption(f,[.096 y+.277 .399 .043],sprintf('(%s) P%d 各研究年度',layout((q-1)*2+1),qs(q)*100),font,9.2,ink);
    left = axes(f,'Position',[.111 y .380 .269],'FontName','Times New Roman','FontSize',8.3, ...
        'Box','off','LineWidth',.62,'TickDir','out','XColor',ink,'YColor',ink, ...
        'XLim',[2017.6 2024.4],'YLim',[0 maxY],'XTick',years,'YTick',0:.2:maxY);
    hold(left,'on');
    for k=1:3
        plot(left,years,vals(:,k),['-' markers(k)],'Color',palette(k,:),'MarkerFaceColor',palette(k,:), ...
            'LineWidth',1.0,'MarkerSize',3.5);
    end
    ylabel(left,'平均精确率（AP）','FontName',font,'FontSize',8.6);
    if q==1
        xticklabels(left,[]);
    else
        xlabel(left,'研究年度起始年份','FontName',font,'FontSize',8.6);
    end

    caption(f,[.630 y+.277 .333 .043],sprintf('(%s) P%d 合并年度 AP 增益',layout((q-1)*2+2),qs(q)*100),font,9.2,ink);
    limit = [-.20 .32];
    right = axes(f,'Position',[.690 y .270 .269],'FontName','Times New Roman','FontSize',8.2, ...
        'Box','off','LineWidth',.62,'TickDir','out','XColor',ink,'YColor','none', ...
        'XLim',limit,'YLim',[.5 4.52],'XTick',-.2:.1:.3,'YTick',[]);
    hold(right,'on');
    xline(right,0,'--','Color',grey,'LineWidth',.65);
    original = increase(increase.quantile==qs(q)&increase.baseline=="season_continuous",:);
    filtered = history(history.quantile==qs(q),:);
    means = original.AP_gain;
    lower = original.lo95;
    upper = original.hi95;
    for name = ["weather","history_only","weather_lag2"]
        row = filtered(filtered.method==name,:);
        means(end+1) = row.full_AP-row.AP;
        lower(end+1) = row.lo95;
        upper(end+1) = row.hi95;
    end
    assert(min(lower)>=limit(1) && max(upper)<=limit(2));
    rows = ["原分季模型","同结构气象模型","仅前两日浓度","气象与隔两日浓度"];
    for j=1:4
        pt = 5-j;
        text(right,limit(1)-.008,pt,rows(j),'FontName',font,'FontSize',8.1,'Color',ink, ...
            'HorizontalAlignment','right','VerticalAlignment','middle','Clipping','off');
        plot(right,[lower(j),upper(j)],[pt pt],'-','Color',palette(3,:),'LineWidth',.87);
        for edge = [lower(j) upper(j)]
            plot(right,[edge edge],pt+[-.07 .07],'-','Color',palette(3,:),'LineWidth',.87);
        end
        plot(right,means(j),pt,'s','Color',palette(3,:),'MarkerFaceColor',palette(3,:),'MarkerSize',3.7);
    end
    if q==1
        xticklabels(right,[]);
    else
        xlabel(right,'完整模型 AP 减对照模型 AP','FontName',font,'FontSize',8.6);
    end
end
caption(f,[.07 .046 .86 .034], ...
    '同键评估 24,974 条站点日。横线为 14 日日期块重抽样的 95% 区间。模型使用当日气象。',font,8,grey);
stem = fullfile(folder,'长沙双高识别_前期污染增益与跨年验证');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function data = readCsv(folder,file,columns)
path = fullfile(folder,file);
options = detectImportOptions(path,'Encoding','UTF-8');
options = setvartype(options,columns,'string');
data = readtable(path,options);
end

function caption(f,position,text,font,size,color)
annotation(f,'textbox',position,'String',text,'LineStyle','none','Margin',0, ...
    'FontName',font,'FontSize',size,'Color',color, ...
    'HorizontalAlignment','center','VerticalAlignment','middle');
end
