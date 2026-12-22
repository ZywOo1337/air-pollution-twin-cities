function beijing_bootstrap_plot(dataFolder)
% Native exact diagonal TreeSHAP; 100 actual block-bootstrap refits.
% Figure is intentionally gated on the independent completed audit.
if nargin<1,dataFolder='E:/2026论文3/outputs/beijing_analysis_20261116/bootstrap';end
audit=jsondecode(fileread(fullfile(dataFolder,'bootstrap_audit.json')));
assert(strcmp(audit.status,'passed') && audit.actual_refits==100 && audit.fixed_full_reference_rows_per_draw==115891);
curves=readtable(fullfile(dataFolder,'main_effect_curves.csv'),'Encoding','UTF-8','TextType','string');
roots=readtable(fullfile(dataFolder,'thresholds.csv'),'Encoding','UTF-8','TextType','string');
out=fullfile(dataFolder,'figures');if ~isfolder(out),mkdir(out);end
names=["Day_RH","CO3"];titles={'(a) 相对湿度','(b) 臭氧'};
labels={'{\fontname{宋体}相对湿度}{\fontname{Times New Roman} / %}',...
    '{\fontname{Times New Roman}O_3}{\fontname{宋体} 浓度}{\fontname{Times New Roman} / (\mug\cdotm^{-3})}'};
lineColor=[24 78 112]/255;bandColor=[181 207 223]/255;rootColor=[160 61 31]/255;
gray=[.42 .42 .42];W=17;H=8.6;
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 W H],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 W H];fig.PaperSize=[W H];
c=curves(curves.n_bins_requested==20,:);
supported=asLogical(c.supported);
rawMin=min([c.baseline_median(supported);c.bootstrap_lo95(supported)]);
rawMax=max([c.baseline_median(supported);c.bootstrap_hi95(supported)]);
span=rawMax-rawMin;limits=5*[floor((rawMin-.34*span)/5),ceil((rawMax+.10*span)/5)];
fullSpan=diff(limits);barY=limits(1)+.17*fullSpan;
for panel=1:2
    r=sortrows(curves(curves.n_bins_requested==20 & curves.feature==names(panel),:),'bin');
    q=roots(roots.n_bins_requested==20 & roots.feature==names(panel),:);
    assert(all(asLogical(r.supported)) && all(r.bootstrap_valid_draws==100));
    ax=axes(fig,'Units','normalized','Position',[.09+.50*(panel-1) .19 .39 .72],...
        'FontName','Times New Roman','FontSize',8,'Box','off','LineWidth',.6,...
        'TickDir','out','TickLength',[.018 .018],'YLim',limits,'Layer','top');hold(ax,'on');
    x=r.x_median;lo=r.bootstrap_lo95;hi=r.bootstrap_hi95;
    hBand=fill(ax,[x;flipud(x)],[lo;flipud(hi)],bandColor,'EdgeColor','none');
    hPoint=plot(ax,x,r.baseline_median,'-o','Color',lineColor,'LineWidth',1.10,...
        'MarkerSize',3.1,'MarkerFaceColor','white','MarkerEdgeColor',lineColor);
    yline(ax,0,'--','Color',[.38 .38 .38],'LineWidth',.6,'HandleVisibility','off');
    if panel==1
        set(ax,'XLim',[15 95],'XTick',20:20:80);
        ylabel(ax,'{\fontname{Times New Roman}PM_{2.5}}{\fontname{宋体} 预测值的主效应}{\fontname{Times New Roman} / (\mug\cdotm^{-3})}',...
            'FontName','宋体','FontSize',8.5,'Interpreter','tex');
    else
        set(ax,'XLim',[0 250],'XTick',0:50:250);
    end
    xlabel(ax,labels{panel},'FontName','宋体','FontSize',8.5,'Interpreter','tex');
    text(ax,0,1.04,titles{panel},'Units','normalized','FontName','宋体','FontSize',9,'VerticalAlignment','bottom');
    for k=1:height(q)
        stable=asLogical(q.reportable(k));
        if stable,color=rootColor;style='-';face=rootColor;else,color=gray;style='--';face='white';end
        point=q.threshold(k);fraction=100*q.match_fraction(k);
        if isfinite(point)
            plot(ax,[point point],[barY 0],':','Color',color,'LineWidth',.65,'HandleVisibility','off');
            plot(ax,point,0,'d','Color',color,'MarkerFaceColor',face,'MarkerSize',4.4,'LineWidth',.8,'HandleVisibility','off');
        end
        if isfinite(q.lo95(k)) && isfinite(q.hi95(k))
            plot(ax,[q.lo95(k) q.hi95(k)],[barY barY],style,'Color',color,'LineWidth',1.2,'HandleVisibility','off');
            for cap=[q.lo95(k) q.hi95(k)]
                plot(ax,[cap cap],barY+[-.018 .018]*fullSpan,'Color',color,'LineWidth',.8,'HandleVisibility','off');
            end
            plot(ax,point,barY,'d','Color',color,'MarkerFaceColor',face,'MarkerSize',3.8,'LineWidth',.8,'HandleVisibility','off');
            value=sprintf('%.1f [%.1f, %.1f]',point,q.lo95(k),q.hi95(k));
        else
            value=sprintf('%.1f',point);
        end
        if stable,status=sprintf('匹配率 %.0f%%',fraction);else,status=sprintf('匹配率 %.0f%%（不稳定）',fraction);end
        textX=point;align='center';xl=xlim(ax);
        if point<xl(1)+.23*diff(xl),textX=xl(1)+.02*diff(xl);align='left';end
        if point>xl(1)+.77*diff(xl),textX=xl(2)-.02*diff(xl);align='right';end
        % Keep the two ozone-root interval labels in separate half-panels.
        if height(q)==2 && panel==2
            if k==1,textX=xl(1)+.02*diff(xl);align='left';else,textX=xl(2)-.02*diff(xl);align='right';end
        end
        text(ax,textX,barY-.033*fullSpan,{['{\fontname{Times New Roman}' value '}'],...
            ['{\fontname{宋体}' status '}']},'FontSize',8,'Interpreter','tex','Color',color,...
            'HorizontalAlignment',align,'VerticalAlignment','top','Clipping','off');
    end
    if panel==1
        hCI=plot(ax,nan,nan,'-d','Color',rootColor,'LineWidth',1,'MarkerSize',3.8,'MarkerFaceColor',rootColor);
        lg=legend(ax,[hPoint hBand hCI],{'全量拟合主效应','重拟合曲线95%区间','零交叉点95%区间'},...
            'FontName','宋体','FontSize',8,'Location','northwest','Box','off');
        if isprop(lg,'ItemTokenSize'),lg.ItemTokenSize=[13 7];end
    end
end
stem=fullfile(out,'Fig_北京精确主效应零交叉与100次重拟合区间');drawnow;
print(fig,[stem '.png'],'-dpng','-r600','-painters');
% print honors the declared170-mm paper size; exportgraphics tightly crops it.
print(fig,[stem '.pdf'],'-dpdf','-painters');
print(fig,[stem '.svg'],'-dsvg','-painters');savefig(fig,[stem '.fig']);close(fig);
fprintf('Completed 170-mm exact-main-effect paper figure from 100 audited full-reference refits.\n');
end

function value=asLogical(value)
if ~islogical(value),value=strcmpi(string(value),'true') | strcmp(string(value),'1');end
end
