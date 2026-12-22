function beijing_regime_thresholds_paper_plot_v3(which)
% Publication figures from the independently audited NEW fixed-regime roots.
% No training, reclustering, threshold selection or fabricated placeholder x.
% Display-only wrapper; the registered v3 M/Python producers remain unchanged.
if nargin<1,which="forest";end
which=string(which);
root='E:/2026论文3/outputs/beijing_optimization_20261117/retrospective_bootstrap/regime_thresholds';
auditFile=fullfile(root,'independent_audit.json');assert(isfile(auditFile),'Run and audit new regime postprocessing first.');
q=jsondecode(fileread(auditFile));assert(string(q.status)=="passed" && q.reference_rows==115891 && q.regimes==8);
out=fullfile(root,'figures');if ~isfolder(out),mkdir(out);end
if ismember(which,["forest","all"])
    t=readTable(fullfile(root,'RH_forest_plot_data.csv'));
    forest(t,"Day_RH",root,out,'Fig_固定气象类别_RH主效应零点');
end
if ismember(which,["ozone","all"])
    t=readTable(fullfile(root,'O3_forest_plot_data.csv'));
    forest(t,"CO3",root,out,'FigS_固定气象类别_O3主效应多根');
end
if ismember(which,["curves","all"]),conditionalCurves(root,out);end
end

function forest(t,feature,root,out,stem)
t=sortrows(t,{'regime_order','root_order'});
assert(all(t.feature==feature) && numel(unique(t.Regime_code))==8 && all(t.total==100));
assert(all(~t.display_CI | (t.point_root_present & t.reportable & t.matched>=80)));
assert(all(isnan(t.threshold(~t.point_root_present))));
support=readTable(fullfile(root,'regime_reference_support.csv'));
winNote="";
if feature=="Day_RH"
    values=[t.threshold(t.point_root_present);t.lo95(t.display_CI);t.hi95(t.display_CI)];
    values=values(isfinite(values));
    if isempty(values),limits=[0 100];
    else,limits=[max(0,5*floor((min(values)-2)/5)),min(100,5*ceil((max(values)+2)/5))];end
    ticks=linspace(limits(1),limits(2),5);xLabel='相对湿度 / %';panelTitle='相对湿度主效应零点（20箱）';
    sensitivity=readTable(fullfile(root,'root_anchor_sensitivity_complete.csv'));
    s15=sensitivity(sensitivity.Regime_code=="WIN-C2" & sensitivity.feature==feature & sensitivity.n_bins_requested==15,:);
    s25=sensitivity(sensitivity.Regime_code=="WIN-C2" & sensitivity.feature==feature & sensitivity.n_bins_requested==25,:);
    assert(height(s15)==1 && height(s25)==1);
    winNote=sprintf('* 冬C2：15箱匹配%d/%d，25箱%d/%d；图示为20箱结果。',s15.matched,s15.total,s25.matched,s25.total);
else
    value=[t.threshold;t.hi95(t.display_CI)];value=value(isfinite(value));
    if isempty(value),upper=max(100,50*ceil(max(support.O3_max)/50));else,upper=max(100,25*ceil(max(value)/25));end
    limits=[0 upper];ticks=linspace(0,upper,5);xLabel='O_3 / (\mu g\cdot m^{-3})';panelTitle='O_3主效应零点（20箱）';
end
% Keep every root; paginate long supplementary forests instead of cutting.
maxRows=24;pages=ceil(height(t)/maxRows);
for page=1:pages
    ids=(page-1)*maxRows+1:min(page*maxRows,height(t));a=t(ids,:);n=height(a);
    heightCm=max(10.8,3.7+.58*n);f=paper(17,heightCm);
    bottom=.20;axisHeight=.72;if feature=="Day_RH",bottom=.235;axisHeight=.685;end
    ax=axesStyle(f,[.265 bottom .485 axisHeight]);hold(ax,'on');
    status=axes('Parent',f,'Units','normalized','Position',[.79 bottom .185 axisHeight],...
        'Color','none','XLim',[0 1],'YLim',[.5 n+.5],'YDir','reverse','Visible','off');hold(status,'on');
    labels=strings(n,1);
    for k=1:n
        code=a.Regime_code(k);color=regimeColor(code);
        numberOfRoots=sum(t.point_root_present(t.Regime_code==code));
        suffix="";if numberOfRoots>1,suffix=" ("+string(a.root_order(k))+")";end
        flag="";if feature=="Day_RH" && code=="WIN-C2",flag="*";end
        labels(k)=a.get_season(k)+" "+extractAfter(code,"-")+flag+suffix+"  n="+commas(a.n_reference(k));
        if a.point_root_present(k)
            if a.display_CI(k)
                plot(ax,[a.lo95(k) a.hi95(k)],[k k],'-','Color',color,'LineWidth',1.15);
                plot(ax,[a.lo95(k) a.lo95(k)],[k-.09 k+.09],'-','Color',color,'LineWidth',.8);
                plot(ax,[a.hi95(k) a.hi95(k)],[k-.09 k+.09],'-','Color',color,'LineWidth',.8);
                face=color;
            else,face='white';end
            plot(ax,a.threshold(k),k,'o','MarkerSize',4.9,'MarkerFaceColor',face,'MarkerEdgeColor',color,'LineWidth',1.05);
            plot(status,.075,k,'o','MarkerSize',4.4,'MarkerFaceColor',face,'MarkerEdgeColor',color,'LineWidth',.9);
            text(status,.21,k,sprintf('%d/100',a.matched(k)),'FontName','Times New Roman','FontSize',8,...
                'VerticalAlignment','middle','Interpreter','none');
        else
            % This marker is in a categorical status panel, not at any RH/O3 x.
            plot(status,.075,k,'d','MarkerSize',4.5,'MarkerFaceColor','white','MarkerEdgeColor',[.35 .35 .35],'LineWidth',.9);
            label="无点根";if contains(a.status(k),"plateau"),label="零区间";end
            text(status,.21,k,label,'FontName','宋体','FontSize',8,'VerticalAlignment','middle','Interpreter','none');
        end
    end
    set(ax,'YLim',[.5 n+.5],'YDir','reverse','YTick',1:n,'YTickLabel',labels,'FontName','宋体','FontSize',7.9,...
        'XLim',limits,'XTick',ticks,'TickLabelInterpreter','none','YGrid','on','XGrid','off','GridAlpha',.10);
    xlabel(ax,xLabel,'FontName','宋体','FontSize',8.5,'Interpreter','tex');
    title(ax,panelTitle,'FontName','宋体','FontSize',9,'FontWeight','normal','Interpreter','tex');
    text(status,.02,0,'匹配 / 状态','FontName','宋体','FontSize',8.5,'VerticalAlignment','bottom','Interpreter','none');
    h1=plot(ax,nan,nan,'o','MarkerFaceColor',[.23 .25 .27],'MarkerEdgeColor',[.23 .25 .27],'MarkerSize',4.5);
    h2=plot(ax,nan,nan,'o','MarkerFaceColor','white','MarkerEdgeColor',[.23 .25 .27],'MarkerSize',4.5);
    h3=plot(ax,nan,nan,'d','MarkerFaceColor','white','MarkerEdgeColor',[.35 .35 .35],'MarkerSize',4.5);
    lg=legend(ax,[h1 h2 h3],{'稳定点根及95%区间','匹配不足80次','无点根或零区间'},...
        'Orientation','horizontal','NumColumns',3,'Box','off','FontName','宋体','FontSize',7.4,'Interpreter','none');
    set(lg,'Units','normalized','Position',[.19 .025 .79 .062]);
    if strlength(winNote)>0
        annotation(f,'textbox',[.07 .10 .89 .05],'String',winNote,'FontName','宋体','FontSize',7.5,...
            'EdgeColor','none','Margin',0,'VerticalAlignment','middle','HorizontalAlignment','center','Interpreter','none');
    end
    name=stem;if pages>1,name=sprintf('%s_p%02d',stem,page);end
    savePaper(f,out,name);writetable(a,fullfile(out,[name '_plotdata.csv']),'Encoding','UTF-8');
end
end

function conditionalCurves(root,out)
t=readTable(fullfile(root,'main_effect_curves.csv'));t=t(t.feature=="Day_RH" & t.n_bins_requested==20,:);
codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
finite=[t.bootstrap_lo95;t.bootstrap_hi95;t.baseline_median];finite=finite(isfinite(finite));
assert(~isempty(finite));span=max(finite)-min(finite);if span==0,span=1;end
yLimits=[min(finite)-.06*span max(finite)+.06*span];f=paper(17,21.5);
for k=1:8
    row=ceil(k/2);col=1+mod(k-1,2);pos=[.115+(col-1)*.465 .805-(row-1)*.219 .365 .164];
    ax=axesStyle(f,pos);hold(ax,'on');p=t(t.Regime_code==codes(k),:);p=sortrows(p,'bin');
    assert(height(p)>=1 && numel(unique(p.n_regime))==1);color=regimeColor(codes(k));
    good=p.supported & isfinite(p.x_median) & isfinite(p.bootstrap_lo95) & isfinite(p.bootstrap_hi95);
    starts=find(good & [true;~good(1:end-1)]);ends=find(good & [~good(2:end);true]);
    for m=1:numel(starts)
        ids=starts(m):ends(m);
        if numel(ids)>=2
            fill(ax,[p.x_median(ids);flipud(p.x_median(ids))],...
                [p.bootstrap_lo95(ids);flipud(p.bootstrap_hi95(ids))],.18*color+.82,'EdgeColor','none');
        end
    end
    y=p.baseline_median;y(~good)=nan;
    plot(ax,p.x_median,y,'-o','Color',color,'LineWidth',1.0,'MarkerSize',2.5,'MarkerFaceColor','white');
    yline(ax,0,'--','Color',[.4 .4 .4],'LineWidth',.55);set(ax,'XLim',[0 100],'XTick',0:25:100,'YLim',yLimits);
    title(ax,sprintf('(%c) %s %s',char('a'+k-1),p.get_season(1),extractAfter(codes(k),'-')),...
        'FontName','宋体','FontSize',8.5,'FontWeight','normal','Interpreter','none');
    text(ax,.97,.07,"n = "+commas(p.n_regime(1)),'Units','normalized','HorizontalAlignment','right',...
        'FontName','Times New Roman','FontSize',7.1,'Interpreter','none');
    if col==1,ylabel(ax,'主效应 / (\mu g\cdot m^{-3})','FontName','宋体','Interpreter','tex','FontSize',7.9);end
    if row==4,xlabel(ax,'相对湿度 / %','FontName','宋体','Interpreter','none','FontSize',8);end
end
savePaper(f,out,'FigS_固定气象类别_RH条件主效应曲线');
writetable(t,fullfile(out,'FigS_RH条件主效应曲线_plotdata.csv'),'Encoding','UTF-8');
end

function color=regimeColor(code)
if endsWith(string(code),"C1"),color=[.10 .37 .56];else,color=[.76 .34 .12];end
end

function t=readTable(path)
assert(isfile(path));opt=detectImportOptions(path,'Encoding','UTF-8','VariableNamingRule','preserve');
textCols=intersect(opt.VariableNames,{'Regime_code','get_season','Regime_description','feature','direction','status'},'stable');
opt=setvartype(opt,textCols,'string');
boolCols=intersect(opt.VariableNames,{'reportable','point_root_present','display_CI','supported','window_right_closed'},'stable');
opt=setvartype(opt,boolCols,'string');
numericCols=intersect(opt.VariableNames,{'regime_order','root_order','candidate_id','n_reference','n_dates','n_full_cluster_rows',...
    'n_station_versions','threshold','lo95','hi95','matched','total','match_fraction','RH_min','RH_median','RH_max',...
    'O3_min','O3_median','O3_max','n_bins_requested','n_regime','n_regime_dates','bin','bin_left','bin_right','n_records',...
    'x_median','baseline_median','bootstrap_median','bootstrap_lo95','bootstrap_hi95','bootstrap_valid_draws',...
    'n_outside_training_range'},'stable');
opt=setvartype(opt,numericCols,'double');t=readtable(path,opt);
for k=1:numel(boolCols),t.(boolCols{k})=ismember(lower(t.(boolCols{k})),["true","1"]);end
end

function f=paper(width,height)
f=figure('Visible','off','Color','white','Units','centimeters','Position',[2 2 width height],...
    'PaperUnits','centimeters','PaperSize',[width height],'PaperPosition',[0 0 width height],...
    'PaperPositionMode','manual','Renderer','painters','InvertHardcopy','off');
end

function ax=axesStyle(f,pos)
ax=axes('Parent',f,'Units','normalized','Position',pos,'Color','white','Box','off',...
    'FontName','Times New Roman','FontSize',8,'LineWidth',.65,'TickDir','out','TickLength',[.012 .012],...
    'XColor',[.17 .17 .17],'YColor',[.17 .17 .17],'Layer','top');
end

function savePaper(f,out,name)
drawnow;stem=fullfile(out,name);
print(f,[stem '.png'],'-dpng','-r600','-painters');
print(f,[stem '.pdf'],'-dpdf','-painters');
print(f,[stem '.svg'],'-dsvg','-painters');savefig(f,[stem '.fig']);close(f);
fprintf('FIXED_REGIME_PAPER_FIGURE %s\n',name);
end

function text=commas(n)
digits=sprintf('%.0f',n);first=mod(numel(digits)-1,3)+1;text=digits(1:first);
for k=first+1:3:numel(digits),text=[text ',' digits(k:k+2)];end
text=string(text);
end
