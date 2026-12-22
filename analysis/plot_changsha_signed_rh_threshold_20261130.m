function plot_changsha_signed_rh_threshold_20261130
% Plot the held-out signed SHAP curve and the separately estimated crossing interval.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'outputs','changsha_four_states_threshold_20261130','stratified');
curve=readtable(fullfile(folder,'各因子带符号SHAP曲线.csv'),'Encoding','UTF-8','TextType','string');
cross=readtable(fullfile(folder,'各因子SHAP过零点_交叉核验.csv'),'Encoding','UTF-8','TextType','string');
group=curve(curve.state==2 & curve.feature=="Day_RH",:);
cross=cross(cross.state==2 & cross.feature=="Day_RH",:);
assert(height(group)==20 && height(cross)==1 && cross.hits==100);

shape=[16.8 9.2];
f=figure('Color','w','Visible','off','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPosition',[0 0 shape],'PaperPositionMode','manual');
cleanup=onCleanup(@() close(f));
a=axes(f,'Position',[.122 .25 .824 .596]);
set(a,'FontName','Times New Roman','FontSize',9,'Box','off','TickDir','out','LineWidth',.65,'Layer','top');
hold(a,'on');
font='宋体';
ink=[.16 .19 .21];
blue=[.04 .32 .50];
grey=[.38 .43 .46];
limits=[floor(min([group.lo95;group.early],[],'omitnan'))-.15, ...
    ceil(max([group.hi95;group.early],[],'omitnan'))+.4];
lims=[cross.conditional_raw_low cross.conditional_raw_high];
patch(a,lims([1 2 2 1]),limits([1 1 2 2]),[.90 .94 .96], ...
    'FaceAlpha',1,'EdgeColor','none','HandleVisibility','off');
yline(a,0,'-','Color',[.61 .64 .66],'LineWidth',.65,'HandleVisibility','off');
y0=plot(a,group.raw_value,group.early,':','LineWidth',1.1,'Color',grey);
y1=errorbar(a,group.raw_value,group.heldout,max(0,group.heldout-group.lo95), ...
    max(0,group.hi95-group.heldout),'-o','Color',blue,'MarkerFaceColor',blue, ...
    'MarkerSize',3.8,'LineWidth',.95,'CapSize',3);
xline(a,cross.raw_value,'--','Color',blue,'LineWidth',.75,'HandleVisibility','off');
text(a,cross.raw_value,limits(2)-.09*diff(limits),sprintf('%.2f%%',cross.raw_value), ...
    'FontName','Times New Roman','FontSize',9,'HorizontalAlignment','center','Color',blue);
set(a,'XLim',[44 101],'YLim',limits,'XTick',45:5:100,'XColor',ink,'YColor',ink);
xlabel(a,'相对湿度 / %','FontName',font,'FontSize',9.5);
ylabel(a,'平均 SHAP（PM_{2.5} 原表尺度）','FontName',font,'FontSize',9.5);
title(a,'扩散较好、PM_{2.5} 偏低情景的相对湿度 SHAP 过零点', ...
    'FontName',font,'FontSize',10.2,'FontWeight','normal');
lg=legend(a,[y1 y0],{'2023.03—2025.02 留出期','2019—2022 逐年留出'}, ...
    'Orientation','horizontal','Box','off','FontName',font,'FontSize',8.8);
set(lg,'Units','normalized','Position',[.251 .919 .55 .042]);
annotation(f,'textbox',[.10 .033 .86 .086], ...
    'String',{'竖线为分箱均值的 95% 重抽样区间，阴影为过零位置的 95% 区间。', ...
              '100 次重训均复现此处过零，横轴为实测相对湿度。'}, ...
    'EdgeColor','none','Margin',0,'VerticalAlignment','middle','HorizontalAlignment','center', ...
    'FontName',font,'FontSize',8.2,'Color',ink);
path=string(fullfile(folder,'长沙四情景_相对湿度SHAP过零点'));
print(f,path+'.png','-dpng','-r600');
exportgraphics(f,path+'.pdf','ContentType','vector');
savefig(f,path+'.fig');
end
