function plot_changsha_ninth_round
% Compare RMSE differences against the eighth round with date-block intervals.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','模型优化','第九轮优化');
scores=readtable(fullfile(folder,'第九轮_统一验证表.csv'),'Encoding','UTF-8','TextType','string');
models=["long_memory_overall","long_memory_guarded","shared_local_overall","shared_local_guarded"];
displayNames=["延长污染与气象历史","兼顾高值的长历史模型","全市共同变化与站点残差","兼顾高值的双层模型"];
selected=ismember(models,unique(scores.model));
models=models(selected);
displayNames=displayNames(selected);
assert(~isempty(models));
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 19 7.6], ...
    'PaperUnits','centimeters','PaperSize',[19 7.6], ...
    'PaperPositionMode','manual','PaperPosition',[0 0 19 7.6]);
colors=[.06 .34 .54;.18 .53 .54;.65 .29 .13;.46 .31 .59];
palette=colors(selected,:);
scopes=["全部","训练期P90以上"];
titles=["(a) 整体 RMSE","(b) 高浓度 RMSE"];
for k=1:2
    a=axes(f,'Position',[.245+.385*(k-1) .27 .325 .53],...
        'FontName','Times New Roman','FontSize',9,'Box','off','TickDir','out','LineWidth',.65);
    hold(a,'on');
    relevant=scores.scope==scopes(k);
    baseline=scores.RMSE(relevant & scores.model=="adaptive_weights");
    assert(isscalar(baseline));
    y=numel(models):-1:1;
    plot(a,[0 0],[.5 numel(models)+.5],'--','LineWidth',.9,'Color',[.49 .50 .52]);
    extent=0;
    for j=1:numel(models)
        row=find(relevant & scores.model==models(j));
        assert(isscalar(row));
        gain=baseline-scores.RMSE(row);
        interval=[scores.RMSE_improvement_lo(row),scores.RMSE_improvement_hi(row)];
        assert(interval(1)<=interval(2));
        extent=[extent interval]; %#ok<AGROW>
        plot(a,interval,[y(j) y(j)],'-','LineWidth',1.1,'Color',palette(j,:));
        plot(a,[interval(1) interval(1)],y(j)+[-.075 .075],'-','LineWidth',.9,'Color',palette(j,:));
        plot(a,[interval(2) interval(2)],y(j)+[-.075 .075],'-','LineWidth',.9,'Color',palette(j,:));
        plot(a,gain,y(j),'o','MarkerSize',5,'MarkerFaceColor',palette(j,:),'MarkerEdgeColor','none');
    end
    padding=max(.12,.12*(max(extent)-min(extent)));
    xlim(a,[min(extent)-padding max(extent)+padding]);
    ylim(a,[.5 numel(models)+.5]);
    if k==1
        axisLimits=xlim(a);
        for j=1:numel(y)
            text(a,axisLimits(1)-.028*diff(axisLimits),y(j),displayNames(j), ...
                'HorizontalAlignment','right','FontName','宋体','FontSize',8.6,'Clipping','off');
        end
    end
    set(a,'YTick',[]);
    title(a,titles(k),'FontName','宋体','FontSize',10,'FontWeight','normal');
    xlabel(a,'RMSE 改善量（第八轮减去候选模型）','FontName','宋体','FontSize',9);
end
annotation(f,'textbox',[.21 .055 .75 .075],'EdgeColor','none','FontName','宋体','FontSize',8.5, ...
    'String','点表示同样本差值，线表示 95% 日期块重抽样区间。正值表示候选误差更小。', ...
    'HorizontalAlignment','center');
path=fullfile(folder,'长沙第九轮_模型误差与配对区间');
print(f,[path '.png'],'-dpng','-r600');
exportgraphics(f,[path '.pdf'],'ContentType','vector');
savefig(f,[path '.fig']);
close(f);
end
