function plot_changsha_o3_background
% Common support and adjusted ozone background contrasts for RH 80--90%.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_four_states_threshold_20261130','o3_background');
support = readtable(fullfile(folder,'四情景_O3背景与配对贡献.csv'), ...
    'Encoding','UTF-8','TextType','string');
support = sortrows(support(support.period=="holdout" & support.split=="median_split" & ...
    support.rh_low==80 & support.model==1,:),'state');
estimate = readtable(fullfile(folder,'湿度80至90_O3背景天气调整.csv'), ...
    'Encoding','UTF-8','TextType','string');
estimate = estimate(estimate.split=="median_split" & estimate.block_days==14,:);
assert(height(support)==4 && height(estimate)==8);

cjk = '宋体';
roman = 'Times New Roman';
ink = [.11 .15 .18];
grey = [.42 .46 .48];
blue = [.06 .32 .54];
orange = [.72 .25 .12];
shade = [.89 .91 .92];
shape = [18.5 9.4];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup = onCleanup(@() close(f));
label(f,[.12 .933 .78 .044],'相对湿度 80%–90% 时臭氧背景与模型贡献的关系',cjk,10.8,ink);
label(f,[.10 .834 .34 .055],'(a) 高、低臭氧组的样本覆盖',cjk,9.5,ink);
label(f,[.58 .834 .37 .055],'(b) 高臭氧组相对低臭氧组的贡献差变化',cjk,9.5,ink);

ax1 = axes(f,'Position',[.103 .235 .367 .500],'FontName',roman,'FontSize',8.7, ...
    'Box','off','TickDir','out','LineWidth',.6,'YColor',ink,'XColor',ink, ...
    'XLim',[.43 4.57],'YLim',[0 600],'XTick',1:4,'YTick',0:150:600);
hold(ax1,'on');
before = [support.low_raw_n,support.high_raw_n];
after = [support.low_n,support.high_n];
for s=1:4
    for g=1:2
        p = s+(g-1.5)*.33;
        patch(ax1,p+[-.155 .155 .155 -.155],[0 0 before(s,g) before(s,g)],shade, ...
            'EdgeColor',grey,'LineWidth',.64);
        if after(s,g)>0
            color = blue;
            if g==2
                color = orange;
            end
            patch(ax1,p+[-.155 .155 .155 -.155],[0 0 after(s,g) after(s,g)],color,'EdgeColor','none');
        end
    end
end
xticklabels(ax1,{'1','2','3','4'});
xlabel(ax1,'情景编号','FontName',cjk,'FontSize',9);
ylabel(ax1,'站点日记录数','FontName',cjk,'FontSize',9);

ax2 = axes(f,'Position',[.659 .235 .302 .500],'FontName',roman,'FontSize',8.7, ...
    'Box','off','TickDir','out','LineWidth',.6,'XColor',ink,'YColor','none', ...
    'XLim',[-1.3 2.2],'YLim',[.45 4.55],'YTick',[],'XTick',-1:2);
hold(ax2,'on');
xline(ax2,0,'--','Color',grey,'LineWidth',.65);
yline(ax2,2.5,':','Color',shade,'LineWidth',.65);
labs = ["2  统一","2  分情景","4  统一","4  分情景"];
positions = [4 3 2 1];
scheme = ["fixed_cells","weather_station"];
for i=1:4
    m = 1+mod(i-1,2);
    s = 2+2*floor((i-1)/2);
    y = positions(i);
    text(ax2,-1.35,y,labs(i),'Clipping','off','HorizontalAlignment','right', ...
         'VerticalAlignment','middle','FontName',cjk,'Color',ink,'FontSize',8.5);
    for g=1:2
        row = estimate(estimate.state==s & estimate.model==m & estimate.controls==scheme(g),:);
        assert(height(row)==1);
        dy = y+(.15-(g-1)*.30);
        color = grey;
        fill = 'w';
        shapeMarker = 'o';
        if g==2
            color = blue;
            fill = blue;
            shapeMarker = 's';
        end
        plot(ax2,[row.lo95,row.hi95],[dy,dy],'-','Color',color,'LineWidth',.83);
        for x=[row.lo95,row.hi95]
            plot(ax2,[x x],dy+[-.055 .055],'-','Color',color,'LineWidth',.83);
        end
        plot(ax2,row.mean,dy,shapeMarker,'Color',color,'MarkerFaceColor',fill,'MarkerSize',4.1);
    end
end
xlabel(ax2,'高臭氧组减低臭氧组（PM_{2.5} 原表尺度）','FontName',cjk,'FontSize',8.5);

legend1 = axes(f,'Position',[.085 .760 .40 .040],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(legend1,'on');
legend2 = axes(f,'Position',[.605 .760 .36 .040],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(legend2,'on');
legendMarker(legend1,.06,'s',grey,shade,'原始');
legendMarker(legend1,.31,'s',blue,blue,'低臭氧保留');
legendMarker(legend1,.67,'s',orange,orange,'高臭氧保留');
legendMarker(legend2,.07,'o',grey,'w','同季同湿度分层');
legendMarker(legend2,.56,'s',blue,blue,'加入站点和气象');
label(f,[.065 .069 .89 .043], ...
    '贡献差为湿度减太阳辐射的平均绝对 SHAP 值。横线为 14 日块聚类 95% 区间。',cjk,8.0,grey);
label(f,[.05 .032 .92 .036], ...
    '1、2 为扩散较好，3、4 为扩散较差。各对依次为 PM_{2.5} 偏高、偏低。',cjk,8.0,grey);

stem = fullfile(folder,'长沙四情景_相对湿度80至90_臭氧背景复核');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function label(f,position,title,font,size,color)
annotation(f,'textbox',position,'String',title,'FontName',font,'FontSize',size, ...
    'LineStyle','none','Margin',0,'Color',color,'HorizontalAlignment','center', ...
    'VerticalAlignment','middle');
end

function legendMarker(ax,x,marker,edge,fill,title)
plot(ax,x,.5,marker,'Color',edge,'MarkerFaceColor',fill,'MarkerSize',4.6);
text(ax,x+.035,.5,title,'FontName','宋体','FontSize',8.0,'Color',[.11 .15 .18], ...
    'VerticalAlignment','middle');
end
