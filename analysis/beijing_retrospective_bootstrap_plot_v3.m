function beijing_retrospective_bootstrap_plot_v3(dataFolder)
% Historical conditional-PM exact main effects, from100 actual block refits.
% The frozen producer and its forward figures are intentionally unchanged.
% This renderer requires the completed independent bootstrap/selection audits.
if nargin<1
    dataFolder='E:/2026论文3/outputs/beijing_optimization_20261117/retrospective_bootstrap';
end
protocol=jsondecode(fileread(fullfile(dataFolder,'protocol.json')));
audit=jsondecode(fileread(fullfile(dataFolder,'bootstrap_audit.json')));
adapterAudit=jsondecode(fileread(fullfile(dataFolder,'selection_adapter_audit.json')));
complete=jsondecode(fileread(fullfile(dataFolder,'bootstrap_complete.json')));
assert(strcmp(audit.status,'passed') && strcmp(adapterAudit.status,'passed'));
assert(protocol.repeats==100 && audit.actual_refits==protocol.repeats);
assert(strcmp(audit.signature,protocol.signature));
assert(audit.fixed_full_reference_rows_per_draw==protocol.reference_rows);
assert(audit.fixed_rounds==protocol.choice.rounds && audit.fixed_depth==protocol.choice.depth);
assert(audit.fixed_child_weight==protocol.choice.child && strcmp(audit.fixed_policy,protocol.choice.policy));
assert(strcmp(complete.signature,protocol.signature) && complete.repeats==protocol.repeats);
assert(strcmp(audit.origin_selection_sha256,protocol.origin_selection_sha256));
assert(strcmp(adapterAudit.origin_selection_sha256,protocol.origin_selection_sha256));
assert(strcmp(protocol.context,'CPM__conditional_O3__shared39'));
curves=readNumericCsv(fullfile(dataFolder,'main_effect_curves.csv'),...
    ["n_bins_requested","bin","bin_left","bin_right","n_records","n_dates","x_median",...
    "baseline_median","bootstrap_median","bootstrap_lo95","bootstrap_hi95","bootstrap_valid_draws"]);
roots=readNumericCsv(fullfile(dataFolder,'thresholds.csv'),...
    ["n_bins_requested","candidate_id","threshold","zero_left","zero_right","window_left",...
    "window_right","matched","total","match_fraction","bootstrap_median","lo95","hi95","anchor_id_20"]);
curves=curves(curves.n_bins_requested==20,:);
roots=roots(roots.n_bins_requested==20,:);
out=fullfile(dataFolder,'figures');if ~isfolder(out),mkdir(out);end
names=["Day_RH","CO3"];
titles={sprintf('(a) 相对湿度  (n = %d)',protocol.reference_rows),...
    sprintf('(b) 臭氧  (n = %d)',protocol.reference_rows)};
xlabels={'{\fontname{宋体}相对湿度}{\fontname{Times New Roman} / %}',...
    '{\fontname{Times New Roman}O_3 MDA8}{\fontname{宋体}浓度}{\fontname{Times New Roman} / (\mu g\cdot m^{-3})}'};
lineColor=[24 78 112]/255;bandColor=[185 211 226]/255;
rootColor=[162 60 35]/255;gray=[.43 .43 .43];
rootCount=arrayfun(@(j)sum(roots.feature==names(j)),1:2);
maxRoots=max([rootCount,1]);W=17;forestCm=.65+.88*maxRoots;H=8.8+forestCm;
fig=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 W H],'Renderer','painters');
fig.PaperUnits='centimeters';fig.PaperPosition=[0 0 W H];fig.PaperSize=[W H];
fig.PaperPositionMode='manual';fig.InvertHardcopy='off';
% Reserve real page space for the root forest; these rows have no SHAP y unit.
forestBottom=.45/H;forestHeight=(forestCm-.45)/H;
curveBottom=(forestCm+1.25)/H;curveHeight=5.85/H;
allSupported=asLogical(curves.supported);
finiteY=[curves.baseline_median(allSupported);curves.bootstrap_lo95(allSupported);curves.bootstrap_hi95(allSupported);0];
finiteY=finiteY(isfinite(finiteY));assert(~isempty(finiteY));
yrange=[min(finiteY),max(finiteY)];span=max(diff(yrange),1);
ylimits=yrange+[-.08 .12]*span;
plotRoots=roots([],:);plotRoots.figure_panel=zeros(0,1);
plotRoots.figure_root_label=strings(0,1);plotRoots.drawn_stable_interval=false(0,1);handles=[];
for panel=1:2
    r=sortrows(curves(curves.feature==names(panel),:),'bin');
    q=sortrows(roots(roots.feature==names(panel),:),'zero_left');
    assert(~isempty(r) && sum(r.n_records)==protocol.reference_rows);
    good=asLogical(r.supported);
    assert(all(r.bootstrap_valid_draws(good)==protocol.repeats));
    assert(all(isfinite(r{good,{'x_median','baseline_median','bootstrap_lo95','bootstrap_hi95'}}),'all'));
    assert(all(q.total==protocol.repeats));
    stable=asLogical(q.reportable);
    plateau=q.root_kind=="zero_plateau";
    assert(all(stable==(q.matched>=80)),'Reporting flags disagree with the frozen80/100 rule');
    assert(~any(stable & plateau),'Zero plateaus must not be reported as point thresholds');
    assert(all(isfinite(q.lo95(stable)) & isfinite(q.hi95(stable))));
    x=r.x_median;baseline=r.baseline_median;lo=r.bootstrap_lo95;hi=r.bootstrap_hi95;
    baseline(~good)=nan;lo(~good)=nan;hi(~good)=nan;
    % Keep every observed bin median and every displayed root/CI in the domain.
    xvalues=[x;q.threshold;q.zero_left;q.zero_right;q.lo95(stable);q.hi95(stable)];
    xvalues=xvalues(isfinite(xvalues));
    xrange=[min(xvalues),max(xvalues)];xspan=max(diff(xrange),1);xl=xrange+[-.045 .045]*xspan;
    if panel==1,xl=[max(0,xl(1)),min(100,xl(2))];else,xl(1)=max(0,xl(1));end
    left=.085+.505*(panel-1);width=.385;
    ax=axes(fig,'Units','normalized','Position',[left curveBottom width curveHeight],...
        'FontName','Times New Roman','FontSize',8,'Box','off','LineWidth',.6,...
        'TickDir','out','TickLength',[.018 .018],'YLim',ylimits,'XLim',xl,'Layer','top');hold(ax,'on');
    bands=contiguous(good & isfinite(lo) & isfinite(hi));hBand=gobjects(0);
    for segment=1:numel(bands)
        ix=bands{segment};if numel(ix)<2,continue;end
        hh=fill(ax,[x(ix);flipud(x(ix))],[lo(ix);flipud(hi(ix))],bandColor,'EdgeColor','none');
        if isempty(hBand),hBand=hh;else,set(hh,'HandleVisibility','off');end
    end
    if isempty(hBand),hBand=fill(ax,nan,nan,bandColor,'EdgeColor','none');end
    hPoint=plot(ax,x,baseline,'-o','Color',lineColor,'LineWidth',1.1,'MarkerSize',3,...
        'MarkerFaceColor','white','MarkerEdgeColor',lineColor);
    yline(ax,0,'--','Color',[.4 .4 .4],'LineWidth',.6,'HandleVisibility','off');
    for k=1:height(q)
        if plateau(k)
            plot(ax,[q.zero_left(k) q.zero_right(k)],[0 0],'-','Color',gray,'LineWidth',2.1,'HandleVisibility','off');
            continue;
        end
        if ~isfinite(q.threshold(k)),continue;end
        if stable(k),color=rootColor;face=rootColor;else,color=gray;face='white';end
        plot(ax,q.threshold(k),0,'d','Color',color,'MarkerFaceColor',face,'MarkerSize',4.2,...
            'LineWidth',.8,'HandleVisibility','off');
    end
    xlabel(ax,xlabels{panel},'FontName','宋体','FontSize',8.5,'Interpreter','tex');
    if panel==1
        ylabel(ax,'{\fontname{Times New Roman}PM_{2.5}}{\fontname{宋体}预测值的主效应}{\fontname{Times New Roman} / (\mu g\cdot m^{-3})}',...
            'FontName','宋体','FontSize',8.5,'Interpreter','tex');
        hRoot=plot(ax,nan,nan,'-d','Color',rootColor,'LineWidth',1.1,'MarkerSize',4,'MarkerFaceColor',rootColor);
        handles=[hPoint,hBand,hRoot];
    end
    text(ax,0,1.045,titles{panel},'Units','normalized','FontName','宋体','FontSize',9,...
        'VerticalAlignment','bottom','Interpreter','none');
    % Root-specific rows prevent overlapping interval labels even for >2roots.
    fr=axes(fig,'Units','normalized','Position',[left forestBottom width forestHeight],...
        'FontName','Times New Roman','FontSize',8,'Box','off','XLim',xl,...
        'YLim',[.25 maxRoots+1.2],'XTick',[],'YTick',[],'Visible','off');hold(fr,'on');
    text(fr,0,1,'{\fontname{宋体}零交叉点及匹配次数}',...
        'Units','normalized','FontSize',8,'Interpreter','tex','VerticalAlignment','top');
    if isempty(q)
        text(fr,0,.58,'20箱曲线未检出零交叉点','Units','normalized','FontName','宋体',...
            'FontSize',8,'Interpreter','none','Color',gray);
    end
    for k=1:height(q)
        y=maxRoots-k+1;point=q.threshold(k);
        if stable(k),color=rootColor;face=rootColor;else,color=gray;face='white';end
        if plateau(k)
            plot(fr,[q.zero_left(k) q.zero_right(k)],[y y],'-','Color',gray,'LineWidth',2.1);
            value=[sprintf('R%d ',k),'{\fontname{宋体}零区间} ',...
                sprintf('%.1f–%.1f   %d/%d',q.zero_left(k),q.zero_right(k),q.matched(k),q.total(k))];
        elseif stable(k)
            plot(fr,[q.lo95(k) q.hi95(k)],[y y],'-','Color',color,'LineWidth',1.1);
            plot(fr,[q.lo95(k) q.lo95(k)],y+[-.065 .065],'-','Color',color,'LineWidth',.75);
            plot(fr,[q.hi95(k) q.hi95(k)],y+[-.065 .065],'-','Color',color,'LineWidth',.75);
            value=sprintf('R%d  %.1f [%.1f, %.1f]   %d/%d',k,point,q.lo95(k),q.hi95(k),q.matched(k),q.total(k));
        else
            value=[sprintf('R%d  %.1f   %d/%d',k,point,q.matched(k),q.total(k)),...
                '{\fontname{宋体}（未达规则）}'];
        end
        if isfinite(point)
            plot(fr,point,y,'d','Color',color,'MarkerFaceColor',face,'MarkerSize',4,'LineWidth',.8);
        end
        text(fr,xl(1),y+.38,['{\fontname{Times New Roman}' value '}'],...
            'FontSize',7.8,'Interpreter','tex','Color',color,'VerticalAlignment','middle','Clipping','off');
        qq=q(k,:);qq.figure_panel=panel;qq.figure_root_label="R"+k;
        qq.drawn_stable_interval=stable(k);plotRoots=[plotRoots;qq]; %#ok<AGROW>
    end
end
lg=legend(handles,{'全量拟合精确主效应','100次重拟合逐箱95%区间','达标根的95%区间'},...
    'FontName','宋体','FontSize',8,'Orientation','horizontal','Box','off','Interpreter','none');
lg.Units='centimeters';lg.Position=[.105*W H-.63 .82*W .40];
if isprop(lg,'ItemTokenSize'),lg.ItemTokenSize=[13 7];end
stem=fullfile(out,'Fig_历史全局RH与O3主效应及阈值');drawnow;
print(fig,[stem '.png'],'-dpng','-r600','-painters');
print(fig,[stem '.pdf'],'-dpdf','-painters');
print(fig,[stem '.svg'],'-dsvg','-painters');savefig(fig,[stem '.fig']);close(fig);
writetable(plotRoots,fullfile(out,'Fig_历史全局RH与O3主效应及阈值_绘图零点.csv'),'Encoding','UTF-8');
c=protocol.choice;
caption=sprintf(['历史期PM2.5条件模型的RH与O3精确主效应及零交叉点。'...
    '固定%d条联合有效站点日参考记录；20分位箱；%d次真实重拟合；%d日历日分块。'...
    '参数来自独立内层验证汇总：深度%d、min_child_weight=%g、%d轮、策略%s。'...
    '线为全量拟合的精确主效应对角线逐箱中位数；阴影为100次实际重拟合逐箱2.5%%–97.5%%百分位区间，并非同时置信带。'...
    '下方R编号按本变量零点从小到大排列，数值为全量拟合零点及匹配根95%%区间，末项为匹配次数/总重拟合次数。'...
    '匹配采用固定锚窗内唯一同向零交叉点，未匹配仍计入100次分母。'...
    '仅匹配至少80/100的点根绘制重拟合区间；未达规则的点根保留空心点与匹配次数；零平台以其原始零区间显示，不构造单一阈值。'...
    '零点表示相对于模型基准的贡献换向，不是污染限值或因果阈值。'],...
    protocol.reference_rows,protocol.repeats,protocol.block_days,c.depth,c.child,c.rounds,c.policy);
fid=fopen(fullfile(out,'Fig_历史全局RH与O3主效应及阈值_图注.txt'),'w','n','UTF-8');
fprintf(fid,'%s\n',caption);fclose(fid);
manifest=struct('status','rendered_from_completed_independent_audits','context',protocol.context,...
    'protocol_signature',protocol.signature,'origin_selection_sha256',protocol.origin_selection_sha256,...
    'actual_refits',audit.actual_refits,'reference_rows',protocol.reference_rows,...
    'primary_bins',20,'features',names,'root_counts',rootCount,'reported_root_counts',...
    arrayfun(@(j)sum(roots.feature==names(j) & asLogical(roots.reportable)),1:2),...
    'choice',c,'paper_width_cm',W,'paper_height_cm',H,'raster_dpi',600,...
    'curve_interval','pointwise_refitted_model_percentiles','root_interval','matched_roots_only_at_least80of100');
fid=fopen(fullfile(out,'Fig_历史全局RH与O3主效应及阈值_render_manifest.json'),'w','n','UTF-8');
fprintf(fid,'%s\n',jsonencode(manifest,PrettyPrint=true));fclose(fid);
fprintf('Historical exact-main-effect figure rendered: N=%d; genuine refits=%d; roots=%s; rounds=%d.\n',...
    protocol.reference_rows,protocol.repeats,mat2str(rootCount),c.rounds);
end

function value=asLogical(value)
if ~islogical(value),value=strcmpi(string(value),'true') | strcmp(string(value),'1');end
end

function pieces=contiguous(mask)
mask=mask(:);starts=find(diff([false;mask])==1);ends=find(diff([mask;false])==-1);
pieces=arrayfun(@(a,b)(a:b)',starts,ends,'UniformOutput',false);
end

function t=readNumericCsv(path,numericNames)
% Explicit types preserve a valid schema even for a header-only no-root CSV.
opts=detectImportOptions(path,'Encoding','UTF-8');
opts=setvartype(opts,intersect(string(opts.VariableNames),numericNames,'stable'),'double');
textNames=setdiff(string(opts.VariableNames),numericNames,'stable');
opts=setvartype(opts,textNames,'string');
t=readtable(path,opts);
end
