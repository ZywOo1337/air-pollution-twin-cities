function plot_changsha_eleventh_round
% Compare paired errors from a common set of Changsha holdout station-days.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','模型优化','第十一轮优化');
window=readtable(fullfile(folder,'第十一轮_双窗口同样本验证.csv'),'Encoding','UTF-8','TextType','string');
sites=readtable(fullfile(folder,'第十一轮_逐站修正_同样本验证.csv'),'Encoding','UTF-8','TextType','string');
utility=readtable(fullfile(folder,'第十一轮_收益门槛_同样本验证.csv'),'Encoding','UTF-8','TextType','string');
window=window(window.date_filter=="全部日期",:);
sites=sites(sites.date_filter=="全部",:);
models=["single_window","consensus","site_risk","site_redistribution","utility_gate"];
labels=["单窗口提高阈值","双窗口平均","逐站风险修正","逐站分配修正","收益门槛修正"];
tables={window,window,sites,sites,utility};
palette=[.10 .35 .58; .26 .48 .56; .59 .31 .16; .50 .28 .47; .31 .38 .22];
scope=["全部","训练期P90以上"];
titles=["(a) 整体站点日","(b) 高浓度站点日"];
shape=[18.5 8.0];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
y=numel(models):-1:1;
for k=1:2
    center=zeros(numel(models),1);
    interval=zeros(numel(models),2);
    for m=1:numel(models)
        candidate=tables{m}(tables{m}.scope==scope(k) & tables{m}.model==models(m),:);
        ref=tables{m}(tables{m}.scope==scope(k) & tables{m}.model=="city_jump_risk_hourly",:);
        assert(height(ref)==1 && height(candidate)==1 && ref.n==candidate.n);
        assert(ismember(ref.n,[7304 483]));
        center(m)=ref.RMSE-candidate.RMSE;
        interval(m,:)=[candidate.RMSE_improvement_lo candidate.RMSE_improvement_hi];
    end
    a=axes(f,'Position',[.223+.387*(k-1),.232,.335,.584], ...
        'FontName','Times New Roman','FontSize',9,'Box','off','TickDir','out','LineWidth',.65);
    hold(a,'on');
    limits=[min(0,min(interval,[],'all')) max(0,max(interval,[],'all'))];
    limits=limits+[-.10 .16]*diff(limits);
    ylim(a,[.5 numel(models)+.5]);
    xlim(a,limits);
    plot(a,[0 0],[.5 numel(models)+.5],'--','LineWidth',.85,'Color',[.48 .50 .52]);
    for m=1:numel(models)
        plot(a,interval(m,:),[y(m) y(m)],'-','LineWidth',1.1,'Color',palette(m,:));
        plot(a,[interval(m,1) interval(m,1)],y(m)+[-.075 .075],'-','LineWidth',.85,'Color',palette(m,:));
        plot(a,[interval(m,2) interval(m,2)],y(m)+[-.075 .075],'-','LineWidth',.85,'Color',palette(m,:));
        plot(a,center(m),y(m),'o','MarkerSize',5,'MarkerFaceColor',palette(m,:),'MarkerEdgeColor','none');
        if k==1
            text(a,limits(1)-.035*diff(limits),y(m),labels(m), ...
                'HorizontalAlignment','right','FontName','宋体','FontSize',9,'Clipping','off');
        end
    end
    set(a,'YTick',[]);
    title(a,titles(k),'FontName','宋体','FontSize',10,'FontWeight','normal');
    xlabel(a,'RMSE 改善量（原表尺度）','FontName','宋体','FontSize',9);
end
annotation(f,'textbox',[.09 .04 .86 .095],'EdgeColor','none','FontName','宋体','FontSize',8.7, ...
    'String','点表示第十轮小时气象风险修正 RMSE 减去候选模型 RMSE，横线为 95% 日期块重抽样区间。', ...
    'HorizontalAlignment','center');
path=fullfile(folder,'长沙第十一轮_同样本误差改善');
print(f,[path '.png'],'-dpng','-r600');
exportgraphics(f,[path '.pdf'],'ContentType','vector');
savefig(f,[path '.fig']);
close(f);
fprintf('Validated and plotted %d comparisons against the round-ten reference.\n',numel(models));
end
