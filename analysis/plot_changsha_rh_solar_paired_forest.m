function plot_changsha_rh_solar_paired_forest(alignedFile)
% Show the already adjudicated paired attribution intervals, without reselection.
root = fileparts(fileparts(mfilename('fullpath')));
source = fullfile(root,'outputs','changsha_four_states_threshold_20261130', ...
    'paired_rh_solar','四情景_同站点日配对贡献.csv');
target = fullfile(root,'outputs','changsha_manuscript_review','day_ahead','threshold_evidence');
model = 1;
supportCount = 24;
subtitle = '统一 XGBoost · 2023 年 3 月至 2025 年 2 月时间留出期';
stemName = '长沙四情景_湿度辐射配对贡献差与双重区间';
if nargin>0
    source = alignedFile;
    target = fileparts(alignedFile);
    model = 2;
    supportCount = 21;
    subtitle = '北京时间自然日重建气象 · 2023 年 3 月至 2025 年 2 月时间留出期';
    stemName = '长沙北京时间自然日_四情景湿度与辐射配对贡献差';
end
if ~isfolder(target)
    mkdir(target);
end
opt = detectImportOptions(source,'Encoding','UTF-8');
opt = setvartype(opt,{'period','scheme'},'string');
opt = setvartype(opt,{'difference','sim_lo','sim_hi','refit_lo','refit_hi','rh','solar'},'double');
allRows = readtable(source,opt);
allRows = allRows(allRows.period=="holdout" & allRows.model==model & allRows.scheme=="RH10",:);
assert(ismember(height(allRows),[40 supportCount]) && nnz(allRows.supported)==supportCount);
data = allRows(allRows.supported==1,:);
assert(all(data.n>=30 & data.dates>=10 & data.blocks>=4));
assert(all(isfinite(data{:,{'difference','sim_lo','sim_hi','refit_lo','refit_hi'}}),'all'));
assert(all(abs(data.difference - (data.rh-data.solar))<1e-7));

states = ["(a) 扩散较好，PM_{2.5} 偏高","(b) 扩散较好，PM_{2.5} 偏低", ...
          "(c) 扩散较差，PM_{2.5} 偏高","(d) 扩散较差，PM_{2.5} 偏低"];
levels = [min(data.low),max(data.high)];
RH = levels(1):10:levels(2)-10;
yrange = [.46 numel(RH)+.72];
xrange = [-5.4 20.6];
ticks = [-5 0 5 10 15 20];
if nargin>0
    minValue=min([data.sim_lo;data.refit_lo]);
    maxValue=max([data.sim_hi;data.refit_hi]);
    lower=min(0,floor(minValue/2.5)*2.5);
    upper=ceil(maxValue/2.5)*2.5;
    ticks=lower:2.5:upper;
    xrange=[lower-.25 upper+.3];
end
assert(min([data.sim_lo;data.refit_lo])>xrange(1) && max([data.sim_hi;data.refit_hi])<xrange(2));
countX=xrange(2)+.2*diff(xrange);
labelX=xrange(1)-.043*diff(xrange);

sheet = [18.0 12.1];
font = '宋体';
latin = 'Times New Roman';
ink = [.11 .15 .19];
shade = [.87 .89 .91];
grey = [.45 .49 .52];
blue = [.08 .34 .55];
brick = [.72 .28 .12];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPositionMode','manual', ...
    'PaperPosition',[0 0 sheet]);
finalize = onCleanup(@() close(f));
caption(f,[.055 .944 .89 .034],'长沙四情景湿度与太阳辐射的配对模型贡献差',font,10.9,ink);
caption(f,[.055 .908 .89 .031],subtitle,font,8.9,grey);

for c=1:4
    side = mod(c-1,2);
    tier = floor((c-1)/2);
    left = .106 + .499*side;
    bottom = .583 - .354*tier;
    caption(f,[left-.026 bottom+.270 .337 .040],states(c),font,9.3,ink);
    ax = axes(f,'Position',[left bottom .292 .251], ...
        'FontName',latin,'FontSize',8.0,'Box','off','TickDir','out','LineWidth',.61, ...
        'XColor',ink,'YColor','none','XLim',xrange,'YLim',yrange,'XTick',ticks, ...
        'YTick',[],'XTickLabelRotation',0);
    hold(ax,'on');
    for yy=1.5:1:numel(RH)-.5
        yline(ax,yy,':','Color',shade,'LineWidth',.58);
    end
    xline(ax,0,'--','Color',grey,'LineWidth',.66);
    text(ax,labelX,yrange(2)+.02,'湿度 / %','FontName',font,'FontSize',8.1, ...
        'HorizontalAlignment','right','VerticalAlignment','bottom','Color',ink,'Clipping','off');
    text(ax,countX,yrange(2)+.02,'记录 / 天','FontName',font,'FontSize',8.1, ...
        'HorizontalAlignment','right','VerticalAlignment','bottom','Color',ink,'Clipping','off');
    for j=1:numel(RH)
        y = numel(RH)+1-j;
        text(ax,labelX,y,sprintf('%d–%d',RH(j),RH(j)+10), ...
            'FontName',latin,'FontSize',8.3,'HorizontalAlignment','right','VerticalAlignment','middle', ...
            'Color',ink,'Clipping','off');
        row = data(data.state==c & data.low==RH(j),:);
        if isempty(row)
            continue
        end
        assert(height(row)==1 && row.high==RH(j)+10);
        segment(ax,[row.sim_lo row.sim_hi],y+.14,blue);
        segment(ax,[row.refit_lo row.refit_hi],y-.14,brick);
        plot(ax,row.difference,y,'d','Color',ink,'MarkerFaceColor',ink,'MarkerSize',3.1);
        text(ax,countX,y,sprintf('%d / %d',row.n,row.dates),'FontName',latin,'FontSize',8.3, ...
            'HorizontalAlignment','right','VerticalAlignment','middle','Color',ink,'Clipping','off');
    end
end
caption(f,[.12 .143 .76 .038], ...
    '配对差 Δ = 平均（|SHAP_{湿度}| - |SHAP_{辐射}|），PM_{2.5} 原表尺度',font,9.2,ink);

key = axes(f,'Position',[.116 .097 .775 .043],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(key,'on');
plot(key,.022,.50,'d','Color',ink,'MarkerFaceColor',ink,'MarkerSize',3.2);
text(key,.041,.50,'配对差点估计','FontName',font,'FontSize',8.25,'Color',ink,'VerticalAlignment','middle');
segment(key,[.267 .324],.50,blue);
text(key,.34,.50,'14 日日期块同步 95% 区间','FontName',font,'FontSize',8.25,'Color',ink,'VerticalAlignment','middle');
segment(key,[.664 .721],.50,brick);
text(key,.737,.50,'100 次重训的 95% 区间','FontName',font,'FontSize',8.25,'Color',ink,'VerticalAlignment','middle');
caption(f,[.034 .035 .932 .045], ...
    '正值表示湿度贡献幅度较大。两项贡献使用同批站点日。未达到 30 条记录、10 天及 4 个日期块的分箱留空。', ...
    font,7.9,grey);
stem = fullfile(target,stemName);
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function segment(ax,bounds,y,c)
plot(ax,bounds,[y y],'-','Color',c,'LineWidth',.95);
for edge=bounds
    plot(ax,[edge edge],y+[-.064 .064],'-','Color',c,'LineWidth',.91);
end
end

function caption(f,position,content,font,size,c)
annotation(f,'textbox',position,'String',content,'LineStyle','none','Margin',0, ...
    'FontName',font,'FontSize',size,'Color',c,'HorizontalAlignment','center','VerticalAlignment','middle');
end
