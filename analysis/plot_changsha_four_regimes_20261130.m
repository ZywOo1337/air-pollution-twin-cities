function plot_changsha_four_regimes_20261130
% Show all station-days and compare the four groups' mean wind and BLH.
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_four_states_threshold_20261130');
read = @(file) readtable(fullfile(folder,file),'Encoding','UTF-8','TextType','string');
d = read('四情景_逐站点日分组.csv');
s = read('四情景_样本及气象与污染物平均值.csv');
s = s(s.dispersion_method == "通风中位数",:);
assert(height(d) == 35646 && numel(unique(d.Site)) == 10);
assert(all(d.VC10 > 0 & d.vc50 > 0 & d.CPM > 0 & d.pm50 > 0));
assert(all(d.state == 1 + 2*(d.VC10 < d.vc50) + (d.CPM <= d.pm50)));
study = sortrows(s(s.period == "全期",:),'state');
late = sortrows(s(s.period == "留出期",:),'state');
assert(isequal(study.records,[6281;11740;9665;7960]));
assert(isequal(late.records,[742;3097;1353;2112]));

font = '宋体';
ink = [.16 .18 .20];
grey = [.49 .51 .54];
palette = [.05 .37 .57; .14 .49 .51; .67 .25 .12; .62 .42 .14];
shape = [20.4 11.2];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperPositionMode','manual','PaperSize',shape,'PaperPosition',[0 0 shape]);
cleanup = onCleanup(@() close(f));

x = log2(d.VC10 ./ d.vc50);
y = log2(d.CPM ./ d.pm50);
xspan = [floor(min(x))-.18,ceil(max(x))+.10];
yspan = [floor(min(y))-.12,ceil(max(y))+.10];
left = axes(f,'Position',[.087 .235 .407 .625]);
style(left,ink);
hold(left,'on');
for k = 1:4
    use = d.state == k;
    zoneX = x(use);
    zoneY = y(use);
    [bin,~,~,ix,iy] = histcounts2(zoneX,zoneY,linspace(xspan(1),xspan(2),71),linspace(yspan(1),yspan(2),71));
    count = bin(sub2ind(size(bin),ix,iy));
    [count,order] = sort(count);
    strength = .23 + .70 * log10(count) ./ max(log10(max(count)),1);
    color = 1 + strength .* (palette(k,:)-1);
    scatter(left,zoneX(order),zoneY(order),3.4,color,'filled','MarkerEdgeColor','none');
end
xline(left,0,'--','Color',grey,'LineWidth',.85);
yline(left,0,'--','Color',grey,'LineWidth',.85);
set(left,'XLim',xspan,'YLim',yspan,'XTick',[-6 -4 -2 0 2 4], ...
    'XTickLabel',{'1/64','1/16','1/4','1','4','16'}, ...
    'YTick',[-5 -4 -3 -2 -1 0 1 2 3], 'YTickLabel',{'1/32','1/16','1/8','1/4','1/2','1','2','4','8'});
title(left,'(a) 全期 35,646 条站点日','FontName',font,'FontSize',10.5,'FontWeight','normal');
xlabel(left,'通风指标 / 本站同季训练期中位数','FontName',font,'FontSize',9.1);
ylabel(left,'实测 PM_{2.5} / 本站同季训练期中位数','FontName',font,'FontSize',9.1);

stateNames = ["较好 · 偏高","较好 · 偏低","较差 · 偏高","较差 · 偏低"];
wind = axes(f,'Position',[.681 .575 .276 .285]);
layer = axes(f,'Position',[.681 .235 .276 .255]);
for axis = [wind layer]
    style(axis,ink);
    hold(axis,'on');
    set(axis,'YLim',[.55 4.45],'YTick',1:4,'YTickLabel',flip(stateNames),'YColor',ink);
end
drawMeans(wind,study.wind_mean_m_s,late.wind_mean_m_s,palette,ink);
drawMeans(layer,study.BLH_mean_m,late.BLH_mean_m,palette,ink);
set(wind,'XLim',[0.7 3.85],'XTick',1:0.5:3.5);
set(layer,'XLim',[275 655],'XTick',300:100:600);
xlabel(wind,'平均近地面风速 / (m·s^{-1})','FontName',font,'FontSize',9.1);
xlabel(layer,'平均边界层高度 / m','FontName',font,'FontSize',9.1);
title(wind,'(b) 各组的扩散条件','FontName',font,'FontSize',10.5,'FontWeight','normal');

annotation(f,'textbox',[.702 .918 .230 .037], ...
    'String','● 全期      ○ 留出期', ...
    'FitBoxToText','off','Margin',0,'EdgeColor','none','FontName',font,'FontSize',8, ...
    'Color',grey,'HorizontalAlignment','center','VerticalAlignment','middle');
annotation(f,'textbox',[.082 .038 .88 .081], ...
    'String',{'通风指标为合成风速与边界层高度的乘积。两轴采用对数间距，虚线标示比值 1。', ...
        '按 2015.03—2023.02 的本站同季中位数分组。横轴达到 1 为扩散较好，纵轴超过 1 为 PM_{2.5} 偏高。'}, ...
    'FitBoxToText','off','Margin',0,'EdgeColor','none','FontName',font,'FontSize',8,'Color',grey,'Interpreter','tex');
base = fullfile(folder,'长沙四情景_全期分组与扩散条件');
print(f,base+".png",'-dpng','-r600');
exportgraphics(f,base+".pdf",'ContentType','vector');
savefig(f,base+".fig");
fprintf('Verified %d observations and %d validation observations.\n',sum(study.records),sum(late.records));
end

function style(ax,ink)
set(ax,'FontName','宋体','FontSize',8.6,'Color','w','XColor',ink,'YColor',ink, ...
    'LineWidth',.65,'Box','off','TickDir','out','TickLength',[.008 .008],'Layer','top');
end

function drawMeans(ax,full,held,palette,ink)
for k = 1:4
    y = 5-k;
    c = palette(k,:);
    plot(ax,[full(k),held(k)],[y+.10,y-.10],'-','Color',.55+.45*c,'LineWidth',.8);
    plot(ax,full(k),y+.10,'o','Color',c,'MarkerFaceColor',c,'MarkerSize',5);
    plot(ax,held(k),y-.10,'o','Color',c,'MarkerFaceColor','w','MarkerSize',5);
end
set(ax,'XGrid','on','GridColor',ink,'GridAlpha',.13);
end
