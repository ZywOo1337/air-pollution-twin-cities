function beijing_cluster_plot(dataFolder)
% Reproducible MATLAB paper figures for the all-station Beijing K-means analysis.
if nargin<1
    dataFolder='E:/2026论文3/outputs/beijing_analysis_20261116/clustering';
end
out=fullfile(dataFolder,'figures');
if ~isfolder(out),mkdir(out);end
p=readtable(fullfile(dataFolder,'类别特征与占比.csv'),'Encoding','UTF-8','TextType','string');
assert(sum(p.n)==127225 && all(p.site_n>0));
seasons=["春季","夏季","秋季","冬季"];
prefixes=["SPR","SUM","AUT","WIN"];
palette=[31 91 121;160 68 36;54 106 83;112 82 145;180 137 39;27 128 145;167 76 111;80 80 80]/255;
markers={'o','s','^','d','v','p','h','>'};
lines={'-','--',':','-.','-','--',':','-.'};
wsRef=max(5,ceil(max(p.WS_median)));
blhRef=max(1000,500*ceil(max(p.BLH_median)/500));

% Radar summaries, matching the accepted Changsha drawing conventions.
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 17 14.2],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 17 14.2];fig.PaperSize=[17 14.2];
positions=[.045 .522 .44 .43;.535 .522 .44 .43;.045 .038 .44 .43;.535 .038 .44 .43];
angles=[pi/2 pi/2+2*pi/3 pi/2+4*pi/3];cx=cos(angles);cy=sin(angles);
for s=1:4
    r=p(startsWith(p.code,prefixes(s)),:);
    ax=axes(fig,'Position',positions(s,:),'Visible','off','XLim',[-1.5 1.5], ...
        'YLim',[-1.63 1.45],'DataAspectRatio',[1 1 1]);hold(ax,'on');
    text(ax,-1.44,1.38,sprintf('(%c) %s','a'+s-1,seasons(s)),'FontName','宋体','FontSize',10);
    for radius=.25:.25:1
        line(ax,radius*[cx cx(1)],radius*[cy cy(1)],'Color',[.78 .80 .82],'LineWidth',.55);
        text(ax,.045,radius,sprintf('%.2g',radius),'FontName','Times New Roman','FontSize',7,'Color',[.35 .37 .39]);
    end
    for a=1:3,line(ax,[0 cx(a)],[0 cy(a)],'Color',[.69 .72 .74],'LineWidth',.55);end
    text(ax,0,-.055,'0','FontName','Times New Roman','FontSize',7,'HorizontalAlignment','center');
    text(ax,0,1.16,{'风速中位数',sprintf('%g m·s^{-1}',wsRef)},'FontName','宋体','FontSize',8.2,'Interpreter','tex','HorizontalAlignment','center');
    text(ax,-1.03,-.82,{'边界层高度中位数',sprintf('%g m',blhRef)},'FontName','宋体','FontSize',8.2,'HorizontalAlignment','center');
    text(ax,1.03,-.82,{'来向集中度','R = 1'},'FontName','宋体','FontSize',8.2,'HorizontalAlignment','center');
    for k=1:height(r)
        v=[r.WS_median(k)/wsRef r.BLH_median(k)/blhRef r.direction_R(k)];
        assert(all(v>=0 & v<=1));
        plot(ax,v([1:3 1]).*cx([1:3 1]),v([1:3 1]).*cy([1:3 1]),'Color',palette(k,:), ...
            'LineWidth',1.15,'Marker',markers{k},'MarkerSize',3.4,'MarkerFaceColor','white','LineStyle',lines{k});
        ly=-1.18-.205*(k-1);
        plot(ax,[-1.3 -1.02],[ly ly],'Color',palette(k,:),'LineWidth',1.15,'Marker',markers{k},'MarkerSize',3.1,'MarkerFaceColor','white','LineStyle',lines{k});
        text(ax,-.94,ly,sprintf('C%d  %.1f%%  %s',r.cluster(k),100*r.fraction(k),r.direction_label(k)), ...
            'FontName','宋体','FontSize',8.1,'VerticalAlignment','middle');
    end
end
savePaper(fig,out,'Fig01_北京分季气象聚类雷达图');

% Full distributions: shares, min-max boxes and conditional wind-from sectors.
W=170;H=205;maxK=max(p.cluster);
assert(maxK<=4,'Use a larger row height before publishing more than four classes.');
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 W/10 H/10],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 W/10 H/10];fig.PaperSize=[W/10 H/10];
left=[12.5 50.5 91.5 135.5];widths=[28.5 32.5 33 29];bottoms=[155 110 65 20];
headers={'季内占比 / %','合成风速 / (m·s^{-1})','边界层高度 / m','有效来向频率 / %'};
for c=1:4,addText(fig,[left(c)-2 194 widths(c)+4 7],headers{c},8.2,'center');end
wsMax=max(9,3*ceil(max(p.WS_max)/3));blhMax=max(3000,1500*ceil(max(p.BLH_max)/1500));
for s=1:4
    r=p(startsWith(p.code,prefixes(s)),:);n=height(r);
    addText(fig,[8 bottoms(s)+32 151 7],sprintf('(%c) %s    n = %s','a'+s-1,seasons(s),commas(sum(r.n))),9,'left');
    a=basicAxes(fig,[left(1) bottoms(s) widths(1) 28],W,H,n);set(a,'XLim',[0 100],'XTick',[0 50 100],'YTick',1:n,'YTickLabel',compose('C%d',r.cluster));
    for k=1:n
        rectangle(a,'Position',[0 k-.21 100*r.fraction(k) .42],'FaceColor',palette(k,:),'EdgeColor','none');
        text(a,100*r.fraction(k)+2,k,sprintf('%.1f',100*r.fraction(k)),'FontName','Times New Roman','FontSize',7.3,'VerticalAlignment','middle');
    end
    b=basicAxes(fig,[left(2) bottoms(s) widths(2) 28],W,H,n);set(b,'XLim',[0 wsMax],'XTick',linspace(0,wsMax,4),'YTick',[]);
    c=basicAxes(fig,[left(3) bottoms(s) widths(3) 28],W,H,n);set(c,'XLim',[0 blhMax],'XTick',linspace(0,blhMax,4),'YTick',[]);
    for k=1:n
        boxAt(b,k,[r.WS_min(k) r.WS_q25(k) r.WS_median(k) r.WS_q75(k) r.WS_max(k) r.WS_mean(k)],palette(k,:));
        boxAt(c,k,[r.BLH_min(k) r.BLH_q25(k) r.BLH_median(k) r.BLH_q75(k) r.BLH_max(k) r.BLH_mean(k)],palette(k,:));
    end
    rose=axes(fig,'Units','normalized','Position',[left(4)/W (bottoms(s)-.5)/H widths(4)/W widths(4)/H], ...
        'XLim',[-1.42 1.42],'YLim',[-1.42 1.42],'Visible','off','DataAspectRatio',[1 1 1]);hold(rose,'on');
    th=(0:7)*pi/4;circle=linspace(0,2*pi,161);
    for radius=[.5 1],plot(rose,radius*sin(circle),radius*cos(circle),'Color',[.71 .73 .75],'LineWidth',.45);end
    names=["北","东北","东","东南","南","西南","西","西北"];
    for d=1:8
        plot(rose,[0 sin(th(d))],[0 cos(th(d))],'Color',[.82 .83 .84],'LineWidth',.4);
        text(rose,1.25*sin(th(d)),1.25*cos(th(d)),names(d),'FontName','宋体','FontSize',7,'HorizontalAlignment','center','VerticalAlignment','middle');
    end
    for k=1:n
        v=[r.p_N(k) r.p_NE(k) r.p_E(k) r.p_SE(k) r.p_S(k) r.p_SW(k) r.p_W(k) r.p_NW(k)];
        assert(abs(sum(v)-1)<1e-12);
        plot(rose,v([1:8 1]).*sin(th([1:8 1])),v([1:8 1]).*cos(th([1:8 1])), ...
            'Color',palette(k,:),'LineStyle',lines{k},'LineWidth',.85,'Marker',markers{k},'MarkerSize',3.1,'MarkerFaceColor','white');
    end
    text(rose,.45,.25,'50','FontName','Times New Roman','FontSize',6.5,'Color',[.34 .34 .34]);
    text(rose,.89,.5,'100','FontName','Times New Roman','FontSize',6.5,'Color',[.34 .34 .34]);
end
leg=axes(fig,'Position',[.22 .016 .56 .025],'Visible','off','XLim',[0 maxK],'YLim',[0 1]);hold(leg,'on');
for k=1:maxK
    x=k-.85;plot(leg,[x x+.32],[.5 .5],'Color',palette(k,:),'LineStyle',lines{k},'LineWidth',1,'Marker',markers{k},'MarkerSize',3.6,'MarkerFaceColor','white');
    text(leg,x+.40,.5,sprintf('C%d',k),'FontName','Times New Roman','FontSize',8.3,'VerticalAlignment','middle');
end
savePaper(fig,out,'Fig02_北京气象类别占比与分布');

% Same-site/season P75 high concentrations, denominator paired-valid station-days.
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 17 7],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 17 7];fig.PaperSize=[17 7];
ax=axes(fig,'Position',[.115 .23 .86 .72],'Box','off','FontName','Times New Roman','FontSize',8,'LineWidth',.6,'TickDir','out');hold(ax,'on');
locations=[];labels=strings(0);offset=0;ymax=max(5,5*ceil(max(p.joint_high_fraction)*100/5));
for s=1:4
    r=p(startsWith(p.code,prefixes(s)),:);n=height(r);x=offset+(1:n);
    for k=1:n
        bar(ax,x(k),100*r.joint_high_fraction(k),.62,'FaceColor',palette(k,:),'EdgeColor','none');
        text(ax,x(k),100*r.joint_high_fraction(k)+.025*ymax,sprintf('%.2f',100*r.joint_high_fraction(k)),'FontName','Times New Roman','FontSize',8,'HorizontalAlignment','center');
    end
    text(ax,mean(x),-.17*ymax,seasons(s),'FontName','宋体','FontSize',8.5,'HorizontalAlignment','center','Clipping','off');
    locations=[locations x];labels=[labels;compose('C%d',r.cluster)];
    if s<4,xline(ax,x(end)+.65,':','Color',[.78 .8 .82],'LineWidth',.5);end
    offset=offset+n+1.3;
end
set(ax,'XTick',locations,'XTickLabel',labels,'XLim',[locations(1)-.8 locations(end)+.8],'YLim',[0 ymax*1.12]);
ylabel(ax,'类内观测双高比例 / %','FontName','宋体','FontSize',9);
savePaper(fig,out,'Fig03_北京类别内观测双高比例');

% Supplement: transparent K selection and date-block robustness.
grid=readtable(fullfile(dataFolder,'Kmeans_全部K候选.csv'),'Encoding','UTF-8','TextType','string');
st=readtable(fullfile(dataFolder,'Kmeans_日期块子抽样稳定性.csv'),'Encoding','UTF-8','TextType','string');
sel=readtable(fullfile(dataFolder,'Kmeans_分季选择与稳定性.csv'),'Encoding','UTF-8','TextType','string');
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 17 7.5],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 17 7.5];fig.PaperSize=[17 7.5];
a=axes(fig,'Position',[.11 .19 .37 .75],'Box','off','FontName','Times New Roman','FontSize',8,'TickDir','out','LineWidth',.6);hold(a,'on');
for s=1:4
    r=sortrows(grid(grid.season==seasons(s),:),'K');
    plot(a,r.K,r.silhouette_exact_all_records,'Color',palette(s,:),'Marker',markers{s},'LineWidth',1,'MarkerFaceColor','white','MarkerSize',3.4);
end
xlabel(a,'类别数 K','FontName','宋体');ylabel(a,'全量精确轮廓系数','FontName','宋体');
set(a,'XLim',[1.7 8.3],'XTick',2:8);legend(a,seasons,'FontName','宋体','FontSize',7,'Location','northeast','Box','off');
text(a,.0,1.04,'(a)','Units','normalized','FontSize',9);
b=axes(fig,'Position',[.61 .19 .37 .75],'Box','off','FontName','Times New Roman','FontSize',8,'TickDir','out','LineWidth',.6);hold(b,'on');
for s=1:4
    v=st.ARI_subset(st.season==seasons(s));q=quantile(v,[0 .25 .5 .75 1]);
    plot(b,[s s],[q(1) q(5)],'-','Color',[.2 .2 .2],'LineWidth',.6);
    rectangle(b,'Position',[s-.22 q(2) .44 max(q(4)-q(2),eps)],'FaceColor',.76+.24*palette(s,:),'EdgeColor',palette(s,:),'LineWidth',.9);
    plot(b,[s-.22 s+.22],[q(3) q(3)],'-','Color',[.1 .1 .1],'LineWidth',1);
    scatter(b,s+.12*sin((1:numel(v))*2.4),v,5,palette(s,:),'filled','MarkerFaceAlpha',.55);
end
set(b,'XTick',1:4,'XTickLabel',seasons,'XLim',[.4 4.6],'YLim',[max(0,floor(min(st.ARI_subset)*10)/10-.02) 1.01]);
set(b,'FontName','宋体');ylabel(b,'调整兰德指数 ARI','FontName','宋体');text(b,.0,1.04,'(b)','Units','normalized','FontName','Times New Roman','FontSize',9);
savePaper(fig,out,'FigS1_北京聚类类别数与日期块稳定性');
fprintf('Completed MATLAB figures: %d classes, %d all-station days; radar references WS=%g BLH=%g.\n',height(p),sum(p.n),wsRef,blhRef);
end

function savePaper(fig,out,name)
drawnow;stem=fullfile(out,name);
print(fig,[stem '.png'],'-dpng','-r600','-painters');
exportgraphics(fig,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
print(fig,[stem '.svg'],'-dsvg','-painters');savefig(fig,[stem '.fig']);close(fig);
end
function ax=basicAxes(fig,pos,W,H,n)
ax=axes(fig,'Units','normalized','Position',pos./[W H W H],'YDir','reverse','YLim',[.45 n+.55], ...
    'Box','off','FontName','Times New Roman','FontSize',7.5,'LineWidth',.6,'TickDir','in','TickLength',[.025 .025]);hold(ax,'on');
end
function boxAt(ax,y,v,color)
plot(ax,[v(1) v(5)],[y y],'-','Color',[.16 .16 .16],'LineWidth',.55);
for x=[v(1) v(5)],plot(ax,[x x],[y-.10 y+.10],'-','Color',[.16 .16 .16],'LineWidth',.6);end
rectangle(ax,'Position',[v(2) y-.21 v(4)-v(2) .42],'FaceColor',.76+.24*color,'EdgeColor',color,'LineWidth',.8);
plot(ax,[v(3) v(3)],[y-.21 y+.21],'-','Color',[.1 .1 .1],'LineWidth',.9);
plot(ax,v(6),y,'d','MarkerSize',3.5,'MarkerFaceColor','white','MarkerEdgeColor',[.1 .1 .1],'LineWidth',.7);
end
function addText(fig,pos,value,size,alignment)
annotation(fig,'textbox',pos./[170 205 170 205],'String',value,'FontName','宋体','FontSize',size, ...
    'EdgeColor','none','Margin',0,'HorizontalAlignment',alignment,'VerticalAlignment','middle','Interpreter','tex');
end
function value=commas(n)
value=regexprep(sprintf('%d',n),'\d(?=(\d{3})+$)','$0,');
end
