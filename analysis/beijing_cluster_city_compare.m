function beijing_cluster_city_compare(outputFolder)
% Independent city/season classes are drawn on identical physical radar scales.
if nargin<1,outputFolder='E:/2026论文3/outputs/beijing_analysis_20261116/clustering';end
out=fullfile(outputFolder,'figures');if ~isfolder(out),mkdir(out);end
cs=readtable(fullfile(outputFolder,'长沙既有雷达数值_双城同尺度复绘输入.csv'), ...
    'Encoding','UTF-8','TextType','string');
bj=readtable(fullfile(outputFolder,'类别特征与占比.csv'),'Encoding','UTF-8','TextType','string');
assert(sum(cs.n)==35646 && sum(bj.n)==127225);
seasons=["春季","夏季","秋季","冬季"];prefixes=["SPR","SUM","AUT","WIN"];
colors=[31 91 121;160 68 36;54 106 83;112 82 145]/255;markers={'o','s','^','d'};
lines={'-','--',':','-.'};angles=[pi/2 pi/2+2*pi/3 pi/2+4*pi/3];cx=cos(angles);cy=sin(angles);
W=170;H=252;fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 W/10 H/10],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 W/10 H/10];fig.PaperSize=[W/10 H/10];
annotation(fig,'textbox',[.045 .965 .44 .025],'String','长沙','FontName','宋体','FontSize',10.5, ...
    'EdgeColor','none','HorizontalAlignment','center','Margin',0);
annotation(fig,'textbox',[.535 .965 .44 .025],'String','北京','FontName','宋体','FontSize',10.5, ...
    'EdgeColor','none','HorizontalAlignment','center','Margin',0);
for s=1:4
    for city=1:2
        if city==1,r=cs(startsWith(cs.code,prefixes(s)),:);else,r=bj(startsWith(bj.code,prefixes(s)),:);end
        left=.045+.49*(city-1);bottom=.727-.238*(s-1);
        ax=axes(fig,'Position',[left bottom .44 .233],'Visible','off','XLim',[-1.5 1.5], ...
            'YLim',[-1.63 1.45],'DataAspectRatio',[1 1 1]);hold(ax,'on');
        text(ax,-1.44,1.38,sprintf('(%c) %s','a'+2*(s-1)+city-1,seasons(s)),'FontName','宋体','FontSize',9.5);
        for radius=.25:.25:1
            plot(ax,radius*[cx cx(1)],radius*[cy cy(1)],'Color',[.78 .80 .82],'LineWidth',.55);
            text(ax,.045,radius,sprintf('%.2g',radius),'FontName','Times New Roman','FontSize',6.8,'Color',[.35 .37 .39]);
        end
        for a=1:3,plot(ax,[0 cx(a)],[0 cy(a)],'Color',[.69 .72 .74],'LineWidth',.55);end
        text(ax,0,-.055,'0','FontName','Times New Roman','FontSize',6.8,'HorizontalAlignment','center');
        text(ax,0,1.16,{'风速中位数','5 m·s^{-1}'},'FontName','宋体','FontSize',7.8,'Interpreter','tex','HorizontalAlignment','center');
        text(ax,-1.03,-.82,{'边界层高度中位数','1500 m'},'FontName','宋体','FontSize',7.8,'HorizontalAlignment','center');
        text(ax,1.03,-.82,{'来向集中度','R = 1'},'FontName','宋体','FontSize',7.8,'HorizontalAlignment','center');
        for k=1:height(r)
            values=[r.WS_median(k)/5 r.BLH_median(k)/1500 r.direction_R(k)];assert(all(values>=0 & values<=1));
            plot(ax,values([1:3 1]).*cx([1:3 1]),values([1:3 1]).*cy([1:3 1]), ...
                'Color',colors(k,:),'LineWidth',1.05,'Marker',markers{k},'MarkerSize',3.1,'MarkerFaceColor','w','LineStyle',lines{k});
            ly=-1.18-.205*(k-1);
            plot(ax,[-1.30 -1.02],[ly ly],'Color',colors(k,:),'LineWidth',1.05,'Marker',markers{k},'MarkerSize',2.9,'MarkerFaceColor','w','LineStyle',lines{k});
            direction=r.direction_label(k);if r.direction_R(k)<.2,direction="来向分散";end
            if city==1,c=r.class(k);fraction=r.season_fraction(k);else,c=r.cluster(k);fraction=r.fraction(k);end
            text(ax,-.94,ly,sprintf('C%d  %.1f%%  %s',c,100*fraction,direction), ...
                'FontName','宋体','FontSize',7.7,'VerticalAlignment','middle');
        end
    end
end
stem=fullfile(out,'Fig04_长沙北京同尺度分季气象聚类雷达图');drawnow;
print(fig,[stem '.png'],'-dpng','-r600','-painters');
exportgraphics(fig,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
print(fig,[stem '.svg'],'-dsvg','-painters');savefig(fig,[stem '.fig']);close(fig);
fprintf('Compared 35646 Changsha and 127225 Beijing station-days with common WS5/BLH1500/R1 axes.\n');
end
