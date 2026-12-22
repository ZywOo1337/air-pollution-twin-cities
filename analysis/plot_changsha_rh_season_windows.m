function plot_changsha_rh_season_windows
% Compare prespecified humidity windows in pooled and stratified holdout results.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'outputs','changsha_four_states_threshold_20261130','followup','season_site');
options={'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve'};
source=readtable(fullfile(folder,'湿度过零点_季节年份与解释站点.csv'),options{:});
window=readtable(fullfile(folder,'湿度过零点_固定窗口定义.csv'),options{:});
keys=["留出期","春季","夏季","秋季","冬季","2023","2024"];
scope=["全期","季节","季节","季节","季节","年份","年份"];
labels=["留出期合计","春季","夏季","秋季","冬季","2023.03–2024.02","2024.03–2025.02"];
ids=zeros(1,numel(keys));
for k=1:numel(keys)
    m=find(source.contrast==scope(k) & source.group==keys(k));
    assert(isscalar(m),'Unexpected seasonal or annual source table.');
    ids(k)=m;
end
t=source(ids,:);
font='宋体';
ink=[.15 .18 .20];
grey=[.43 .46 .49];
blue=[.06 .32 .52];
rust=[.67 .29 .13];
available=[t.left_n>=window.min_rows & t.left_dates>=window.min_dates, ...
           t.right_n>=window.min_rows & t.right_dates>=window.min_dates];
assert(isequal(available(:,2),logical([1 0 0 0 1 1 1]')));

shape=[18.9 10.7];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup=onCleanup(@() close(f));
yl=[1.15 10.43];
y=[9.35 7.65 6.72 5.79 4.86 2.98 2.05]';
offset=[.15 -.15];
color=[blue;rust];
point='os';
heading([.07 .893 .86 .042],'扩散较好、PM_{2.5} 偏低情景的湿度贡献',font,10.8,ink,f);

forestPosition=[.236 .190 .472 .603];
a=axes(f,'Position',forestPosition,'FontName','Times New Roman','FontSize',9, ...
    'Box','off','TickDir','out','LineWidth',.65,'XColor',ink,'YColor',ink,'Layer','top');
hold(a,'on');
xlim(a,[-5.25 2.1]);
ylim(a,yl);
set(a,'YTick',[],'XTick',-5:2,'XGrid','on','GridAlpha',.33);
xline(a,0,'--','Color',[.49 .51 .53],'LineWidth',.78,'HandleVisibility','off');
for yy=[8.61 3.99]
    yline(a,yy,'-','Color',[.88 .90 .91],'LineWidth',.65,'HandleVisibility','off');
end
z=[t.left_mean t.right_mean];
lo=[t.left_lo t.right_lo];
hi=[t.left_hi t.right_hi];
names=[string(sprintf('%.2f–%.2f%%',window.left_rh_low,window.left_rh_high)); ...
       string(sprintf('%.2f–%.2f%%',window.right_rh_low,window.right_rh_high))];
h=gobjects(2,1);
for j=1:2
    good=available(:,j) & isfinite(lo(:,j)) & isfinite(hi(:,j));
    h(j)=errorbar(a,z(good,j),y(good)+offset(j),max(0,z(good,j)-lo(good,j)), ...
        max(0,hi(good,j)-z(good,j)),'horizontal','LineStyle','none','Marker',point(j), ...
        'Color',color(j,:),'MarkerFaceColor',color(j,:),'MarkerSize',4.4,'LineWidth',.9,'CapSize',4);
end
xlabel(a,'相对湿度对估计值的平均 SHAP（原表尺度）','FontName',font,'FontSize',9.2);
lg=legend(a,h,cellstr(names),'Orientation','horizontal','Box','off','FontName',font,'FontSize',8.9);
set(lg,'Units','normalized','Position',[.253 .825 .49 .047]);
set(a,'Position',forestPosition);

side=axes(f,'Position',[.045 .190 .177 .603],'Visible','off','XLim',[0 1],'YLim',yl);
for i=1:numel(labels)
    text(side,.97,y(i),labels(i),'FontName',font,'FontSize',8.7,'Color',ink, ...
        'HorizontalAlignment','right','VerticalAlignment','middle');
end
text(side,.19,8.25,'按季节','FontName',font,'FontSize',8,'Color',grey);
text(side,.19,3.59,'按留出年份','FontName',font,'FontSize',8,'Color',grey);

c=axes(f,'Position',[.735 .190 .23 .603],'Visible','off','XLim',[0 1],'YLim',yl);
counts=[t.left_n t.right_n];
dates=[t.left_dates t.right_dates];
for j=1:2
    xpos=.25+.50*(j-1);
    text(c,xpos,10.07,names(j),'FontName','Times New Roman','FontSize',8.5,'Color',color(j,:), ...
        'HorizontalAlignment','center','VerticalAlignment','middle');
    for i=1:height(t)
        valueColor=ink;
        if ~available(i,j)
            valueColor=grey;
        end
        text(c,xpos,y(i),sprintf('%d / %d',counts(i,j),dates(i,j)), ...
            'FontName','Times New Roman','FontSize',9,'Color',valueColor, ...
            'HorizontalAlignment','center','VerticalAlignment','middle');
    end
end
heading([.737 .818 .225 .028],'站点日数 / 日期数',font,8.6,ink,f);
heading([.045 .012 .92 .065],{'点为窗口内平均贡献，横线为 100 次日期块重训的 95% 重抽样区间。', ...
    '单个窗口少于 30 条站点日或 10 个日期时不绘点。两窗口按原表湿度值划定。'},font,8,grey,f);
stem=string(fullfile(folder,'长沙湿度贡献_分季节与年份复核'));
print(f,stem+".png",'-dpng','-r600');
exportgraphics(f,stem+".pdf",'ContentType','vector');
savefig(f,stem+".fig");
end

function heading(position,label,font,fontSize,color,f)
annotation(f,'textbox',position,'String',label,'FontName',font,'FontSize',fontSize,'EdgeColor','none', ...
    'Margin',0,'HorizontalAlignment','center','VerticalAlignment','middle','Color',color);
end
