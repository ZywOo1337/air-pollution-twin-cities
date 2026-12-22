function plot_changsha_state_groups
% Visualize the station/season median rules and their observed sample counts.
root=fileparts(fileparts(mfilename('fullpath')));
source=fullfile(root,'outputs','changsha_four_states_20261120','全部站点日四情景.csv');
output=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景');
opts=detectImportOptions(source,'Encoding','UTF-8');
opts=setvartype(opts,{'Date','Site'},'string');
opts.SelectedVariableNames={'Site','Date','CPM','VC10','pm50','vc50','state'};
d=readtable(source,opts);
test=datetime(d.Date,'InputFormat','yyyy-MM-dd')>=datetime(2023,3,1);
x=d.VC10./d.vc50;
y=d.CPM./d.pm50;
assert(all(isfinite(x)&isfinite(y)&x>0&y>0));
state=1+2*(x<1)+(y<=1);
assert(height(d)==35646 && sum(test)==7304 && isequal(state,d.state));
font='宋体';
palette=[.77 .32 .09; .02 .46 .40; .62 .24 .41; .09 .40 .67];
names=["扩散较好，PM_{2.5}偏高";"扩散较好，PM_{2.5}偏低"; ...
       "扩散较差，PM_{2.5}偏高";"扩散较差，PM_{2.5}偏低"];
periodN=[height(d) sum(test)];
counts=zeros(4,2);
pm=zeros(4,2);
vc=zeros(4,2);
sites=zeros(4,1);
for k=1:4
    use=state==k;
    for p=1:2
        mask=use & (p==1 | test);
        counts(k,p)=sum(mask);
        pm(k,p)=median(d.CPM(mask));
        vc(k,p)=median(d.VC10(mask));
    end
    sites(k)=numel(unique(d.Site(use)));
end
percent=100*counts./periodN;
labels=replace(names,"PM_{2.5}","PM2.5");
outTable=table((1:4)',labels,counts(:,1),percent(:,1),counts(:,2),percent(:,2), ...
    pm(:,1),pm(:,2),vc(:,1),vc(:,2),sites, ...
    'VariableNames',{'state','scenario','all_n','all_percent','test_n','test_percent', ...
    'all_PM25_median','test_PM25_median','all_VC_median_m2_s','test_VC_median_m2_s','sites'});
writetable(outTable,fullfile(output,'四情景分布及实测值汇总.csv'),'Encoding','UTF-8');
disp(outTable);

fig=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 19.5 10.2]);
ax=axes(fig,'Position',[.101 .17 .378 .67],'FontName','Times New Roman','FontSize',9, ...
    'Box','off','TickDir','out','LineWidth',.65,'XScale','log','YScale','log','Layer','top');
hold(ax,'on');
for k=1:4
    use=state==k;
    scatter(ax,x(use),y(use),4.6,palette(k,:),'filled','MarkerFaceAlpha',.12,'MarkerEdgeColor','none');
end
xline(ax,1,'--','Color',[.19 .19 .19],'LineWidth',.85);
yline(ax,1,'--','Color',[.19 .19 .19],'LineWidth',.85);
xlim(ax,[.008 13]);
ylim(ax,[.018 9]);
xticks(ax,[.01 .03 .1 .3 1 3 10]);
xticklabels(ax,{'0.01','0.03','0.1','0.3','1','3','10'});
yticks(ax,[.02 .05 .1 .25 .5 1 2 4 8]);
yticklabels(ax,{'0.02','0.05','0.1','0.25','0.5','1','2','4','8'});
text(ax,.033,5.8,'扩散较差','FontName',font,'FontSize',8.7,'Color',[.16 .16 .16]);
text(ax,1.2,5.8,'扩散较好','FontName',font,'FontSize',8.7,'Color',[.16 .16 .16]);
text(ax,.013,1.25,'PM_{2.5} 偏高','FontName',font,'FontSize',8.4,'Color',[.16 .16 .16]);
text(ax,.013,.73,'PM_{2.5} 偏低','FontName',font,'FontSize',8.4,'Color',[.16 .16 .16]);
xlabel(ax,'通风指标 / 本站同季训练期中位数','FontName',font,'FontSize',9.6);
ylabel(ax,'实测 PM_{2.5} / 本站同季训练期中位数','FontName',font,'FontSize',9.6);
title(ax,'(a)  站点日分布与分组界线','FontName',font,'FontSize',10,'FontWeight','normal');

ax=axes(fig,'Position',[.706 .17 .266 .67],'FontName','Times New Roman','FontSize',9, ...
    'TickDir','out','LineWidth',.65,'Box','off');
hold(ax,'on');
ys=[4 3 2 1];
for k=1:4
    for p=1:2
        y0=ys(k)+.17*(3-2*p);
        width=percent(k,p);
        color=palette(k,:);
        if p==1
            patch(ax,[0 width width 0],y0+[-.12 -.12 .12 .12],color,'EdgeColor','none');
        else
            patch(ax,[0 width width 0],y0+[-.095 -.095 .095 .095],'w','EdgeColor',color,'LineWidth',1);
        end
        text(ax,width+1.35,y0,sprintf('%.1f',width),'FontName','Times New Roman', ...
            'FontSize',8.5,'VerticalAlignment','middle','Color',[.14 .14 .14]);
    end
    text(ax,-2,ys(k),names(k),'FontName',font,'FontSize',8.7,'HorizontalAlignment','right', ...
        'VerticalAlignment','middle','Color',palette(k,:),'Clipping','off');
end
yticks(ax,[]);
xlim(ax,[0 51]); ylim(ax,[.45 4.58]);xticks(ax,0:10:50);
xlabel(ax,'站点日占比 / %','FontName',font,'FontSize',9.6);
title(ax,'(b)  各情景样本占比','FontName',font,'FontSize',10,'FontWeight','normal');
legFull=patch(ax,nan,nan,[.32 .32 .32],'EdgeColor','none');
legTest=patch(ax,nan,nan,'w','EdgeColor',[.32 .32 .32],'LineWidth',1);
leg=legend(ax,[legFull legTest],{'全期（n = 35,646）','验证期（n = 7,304）'}, ...
    'Box','off','Orientation','horizontal','FontName',font,'FontSize',8.5,'Units','normalized');
p=leg.Position;
leg.Position=[.73-p(3)/2 .926 p(3) p(4)];
base=fullfile(output,'长沙四种扩散污染情景_分组效果');
exportgraphics(fig,[base '.png'],'Resolution',600);
exportgraphics(fig,[base '.pdf'],'ContentType','vector');
savefig(fig,[base '.fig']);
close(fig);
end
