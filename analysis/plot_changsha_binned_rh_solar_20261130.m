function plot_changsha_binned_rh_solar_20261130(curveFile,candidateFile,countFile,mainOutput,detailOutput)
% Draw four straight-segment attribution curves and a separate crossing detail.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'outputs','changsha_four_states_threshold_20261130','sensitivity');
if nargin==0
    curveFile=fullfile(folder,'极差标准化_主图分箱数据.csv');
    candidateFile=fullfile(folder,'极差标准化_候选交点核验.csv');
    countFile=fullfile(folder,'分组样本与标准化越界记录.csv');
    mainOutput=fullfile(folder,'长沙四情景_湿度与太阳辐射_SHAP分箱');
    detailOutput=fullfile(folder,'长沙四情景_湿度与太阳辐射_候选交点放大');
end
data=readtable(curveFile,'Encoding','UTF-8','TextType','string');
data=data(data.form=="magnitude",:);
group=readtable(countFile,'Encoding','UTF-8','TextType','string');
group=sortrows(group(group.period=="test",:),'state');
assert(isequal(group.state,(1:4)') && height(data)==4*data.bins(1));
style.font='宋体';
style.ink=[.15 .17 .18];
style.RH=[.03 .34 .53];
style.SSR=[.68 .24 .10];
style.grey=[.42 .45 .48];
labels=["扩散较好，PM_{2.5} 偏高","扩散较好，PM_{2.5} 偏低", ...
        "扩散较差，PM_{2.5} 偏高","扩散较差，PM_{2.5} 偏低"];

f=makeFigure([18.6 14.6]);
cleanup=onCleanup(@() close(f));
positions=[.105 .556 .391 .340;.562 .556 .391 .340; ...
           .105 .140 .391 .340;.562 .140 .391 .340];
limits=[0 4*ceil(max([data.rh_hi;data.ssr_hi],[],'omitnan')/4)];
for state=1:4
    ax=axes(f,'Position',positions(state,:));
    p=drawCurves(ax,data(data.state==state,:),style);
    xlim(ax,[0 1]);
    ylim(ax,limits);
    set(ax,'XTick',0:.2:1);
    xtickformat(ax,'%.1f');
    if state<=2
        set(ax,'XTickLabel',[]);
    end
    if mod(state,2)==0
        set(ax,'YTickLabel',[]);
    else
        ylabel(ax,'平均 |SHAP|（PM_{2.5} 原表尺度）','FontName',style.font,'FontSize',9.1);
    end
    title(ax,sprintf('(%c) %s  (n = %d)','a'+state-1,labels(state),group.n(state)), ...
        'FontName',style.font,'FontSize',9.6,'FontWeight','normal');
end
makeLegend(ax,p,style,[.255 .941 .54 .035]);
caption(f,[.17 .075 .72 .032],'极差标准化值 z（无量纲）',style,9.4);
caption(f,[.075 .022 .88 .034], ...
    sprintf('全轴等分为 %d 箱，点为箱内均值，竖线为 95%% 日期块重抽样区间。空白处样本支持不足。',data.bins(1)),style,8.0);
saveFigure(f,mainOutput);
clear cleanup;

if strlength(string(detailOutput))==0
    return
end
candidate=readtable(candidateFile,'Encoding','UTF-8','TextType','string');
assert(height(candidate)==2 && all(candidate.state==2 & candidate.stable==0));
f=makeFigure([16.8 8.8]);
cleanup=onCleanup(@() close(f));
ax=axes(f,'Position',[.115 .205 .831 .557]);
d=data(data.state==2,:);
p=drawCurves(ax,d,style);
xlim(ax,[.345 .505]);
levels=d.z>=.345&d.z<=.505;
ylim(ax,[max(0,min([d.rh_lo(levels);d.ssr_lo(levels)],[],'omitnan')-.16) ...
         max([d.rh_hi(levels);d.ssr_hi(levels)],[],'omitnan')+.22]);
xticks(ax,[.35 .375 .4 .425 .45 .475 .5]);
xtickformat(ax,'%.3f');
for i=1:height(candidate)
    xline(ax,candidate.z(i),'--','Color',style.grey,'LineWidth',.75,'HandleVisibility','off');
    text(ax,candidate.z(i),ax.YLim(2)-.065*diff(ax.YLim),sprintf('%.3f',candidate.z(i)), ...
        'HorizontalAlignment','center','FontName','Times New Roman','FontSize',9.4,'Color',style.ink);
end
xlabel(ax,'极差标准化值 z（无量纲）','FontName',style.font,'FontSize',9.4);
ylabel(ax,'平均 |SHAP|（PM_{2.5} 原表尺度）','FontName',style.font,'FontSize',9.4);
title(ax,'扩散较好、PM_{2.5} 偏低情景的候选交点', ...
    'FontName',style.font,'FontSize',10.5,'FontWeight','normal');
makeLegend(ax,p,style,[.235 .905 .54 .05]);
caption(f,[.070 .026 .89 .064], ...
    '竖虚线标示局部交点。100 次模型重训中，两个交点各复现 33 次，均未达到稳健性要求。',style,8.1);
saveFigure(f,detailOutput);
end

function f=makeFigure(shape)
f=figure('Visible','off','Color','white','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
end

function p=drawCurves(a,d,s)
set(a,'FontName','Times New Roman','FontSize',8.9,'Box','off','TickDir','out','LineWidth',.65, ...
    'XColor',s.ink,'YColor',s.ink,'YGrid','on','GridColor',[.82 .85 .86],'GridAlpha',.55,'Layer','top');
hold(a,'on');
p(1)=errorbar(a,d.z,d.RH,max(0,d.RH-d.rh_lo),max(0,d.rh_hi-d.RH),'-o', ...
    'Color',s.RH,'MarkerFaceColor',s.RH,'MarkerSize',3.9,'LineWidth',.95,'CapSize',3);
p(2)=errorbar(a,d.z,d.SSR,max(0,d.SSR-d.ssr_lo),max(0,d.ssr_hi-d.SSR),'--s', ...
    'Color',s.SSR,'MarkerFaceColor','white','MarkerSize',3.6,'LineWidth',.95,'CapSize',3);
end

function makeLegend(a,p,s,place)
lg=legend(a,p,{'相对湿度','太阳辐射'},'Orientation','horizontal','Box','off','FontName',s.font,'FontSize',9.4);
set(lg,'Units','normalized','Position',place);
end

function caption(f,pos,words,s,fontsize)
annotation(f,'textbox',pos,'String',words,'EdgeColor','none','Margin',0,'FontName',s.font, ...
    'FontSize',fontsize,'HorizontalAlignment','center','VerticalAlignment','middle','Color',s.ink);
end

function saveFigure(f,path)
path=string(path);
print(f,path+".png",'-dpng','-r600');
exportgraphics(f,path+".pdf",'ContentType','vector');
savefig(f,path+".fig");
end
