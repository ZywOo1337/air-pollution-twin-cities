function beijing_case_fixed_threshold_plot
% True hourly observations for the supplemental fixed-concentration case.
% All35stations are preserved; medians/IQRs are display summaries only.
root=fileparts(fileparts(mfilename('fullpath')));
caseDir=fullfile(root,'outputs','beijing_analysis_20261116','cases','fixed_threshold_supplement');
out=fullfile(caseDir,'figures');
if ~exist(out,'dir'),mkdir(out);end
D=readtable(fullfile(caseDir,'固定阈值推荐候选_真实小时中位数四分位数_作图CSV.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
D=D(D.station_group=="all35" & D.event_id=="BEIJING-FIXED-CORE-20150712",:);
D=sortrows(D,'offset_hours_from_core_start');
assert(height(D)==96,'Expected96true hourly endpoints.');
x=D.offset_hours_from_core_start;
pm=[0 .447 .698];oz=[.800 .380 0];tc=[.765 .235 .180];sc=[.590 .410 0];bc=[.290 .320 .610];wc=[0 .500 .390];
set(groot,'defaultAxesFontName','Times New Roman','defaultAxesFontSize',8, ...
    'defaultAxesLineWidth',.65,'defaultTextFontName','SimSun','defaultTextFontSize',8.5);
fig=figure('Visible','off','Color','w','Units','centimeters', ...
    'Position',[3 2 17 15.6],'Renderer','painters');
set(fig,'PaperUnits','centimeters','PaperSize',[17 15.6],'PaperPosition',[0 0 17 15.6], ...
    'InvertHardcopy','off');
annotation(fig,'textbox',[.11 .949 .78 .03],'String', ...
    '2015-07-12 (SUM-C1)', 'FontName','Times New Roman','FontSize',9, ...
    'HorizontalAlignment','center','EdgeColor','none','Margin',0);
annotation(fig,'textbox',[.10 .919 .80 .026],'String', ...
    '固定浓度联合高值31/32站；全部气象与污染条件合格7/32站', ...
    'FontName','SimSun','FontSize',8.5,'HorizontalAlignment','center','EdgeColor','none','Margin',0);
dates=datetime(2015,7,12)+hours([-48 -24 0 24 48]);
ticklabels=cellstr(string(dates,'MM-dd'));
y=[.738 .528 .318 .108];w=.76;h=.166;

ax=axes(fig,'Position',[.12 y(1) w h]);
styleCaseAxis(ax,[0 top(max(D.("PM2.5_P75"),[],'omitnan'))],ticklabels,false);
[band,medianline]=bandCurve(ax,x,D.("PM2.5_P25"),D.("PM2.5_median"),D.("PM2.5_P75"),pm);
ylabel(ax,'PM_{2.5} / (\mu g m^{-3})','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');
panel(ax,'a');
n=D.("PM2.5_n")(x>0 & x<=24);validCount(ax,n);

ax=axes(fig,'Position',[.12 y(2) w h]);
styleCaseAxis(ax,[0 top(max(D.O3_P75,[],'omitnan'))],ticklabels,false);
bandCurve(ax,x,D.O3_P25,D.O3_median,D.O3_P75,oz);
ylabel(ax,'O_3 / (\mu g m^{-3})','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');
panel(ax,'b');n=D.O3_n(x>0 & x<=24);validCount(ax,n);

ax=axes(fig,'Position',[.12 y(3) w h]);
yyaxis(ax,'left');
tempLim=[floor(min(D.T2m_C_P25,[],'omitnan')/5)*5,ceil(max(D.T2m_C_P75,[],'omitnan')/5)*5];
styleCaseAxis(ax,tempLim,ticklabels,false);
bandCurve(ax,x,D.T2m_C_P25,D.T2m_C_median,D.T2m_C_P75,tc);
ylabel(ax,'T / ^{\circ}C','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');ax.YAxis(1).Color=tc;
yyaxis(ax,'right');plot(ax,x,D.SSR_Wm2_median,'-','Color',sc,'LineWidth',.95);
ylim(ax,[0 top(max(D.SSR_Wm2_P75,[],'omitnan'))]);
ylabel(ax,'SSR / (W m^{-2})','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');ax.YAxis(2).Color=sc;
set(ax,'XTickLabel',[]);yyaxis(ax,'left');panel(ax,'c');

ax=axes(fig,'Position',[.12 y(4) w h]);
yyaxis(ax,'left');
styleCaseAxis(ax,[0 top(max(D.BLH_m_P75,[],'omitnan'))],ticklabels,true);
bandCurve(ax,x,D.BLH_m_P25,D.BLH_m_median,D.BLH_m_P75,bc);
ylabel(ax,'BLH / m','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');ax.YAxis(1).Color=bc;
yyaxis(ax,'right');plot(ax,x,D.WS10_scalar_ms_median,'-','Color',wc,'LineWidth',.95);
ylim(ax,[0 top(max(D.WS10_scalar_ms_P75,[],'omitnan'))]);
ylabel(ax,'WS / (m s^{-1})','FontName','Times New Roman','FontSize',8.5,'Interpreter','tex');ax.YAxis(2).Color=wc;
yyaxis(ax,'left');panel(ax,'d');
xlabel(ax,'北京时间 / 月-日','FontName','SimSun','FontSize',8.5);
drawnow;
base=fullfile(out,'北京固定阈值联合高值单日_20150712真实小时演变');
exportgraphics(fig,[base '.png'],'Resolution',600,'BackgroundColor','white');
exportgraphics(fig,[base '.pdf'],'ContentType','vector','BackgroundColor','white');
print(fig,[base '.svg'],'-dsvg','-painters');savefig(fig,[base '.fig']);close(fig);
fprintf('Supplemental fixed-concentration figure written: %s\n',base);
end

function styleCaseAxis(ax,yl,ticklabels,showX)
hold(ax,'on');xlim(ax,[-48 48]);ylim(ax,yl);
set(ax,'Box','off','TickDir','out','TickLength',[.012 .012],'Layer','top', ...
    'XTick',[-48 -24 0 24 48],'FontSize',8,'XColor',[.1 .1 .1],'YColor',[.1 .1 .1]);
patch(ax,[0 24 24 0],[yl(1) yl(1) yl(2) yl(2)],[.94 .94 .94], ...
    'EdgeColor','none','HandleVisibility','off');
plot(ax,[0 0],yl,':','Color',[.67 .67 .67],'LineWidth',.6,'HandleVisibility','off');
plot(ax,[24 24],yl,':','Color',[.67 .67 .67],'LineWidth',.6,'HandleVisibility','off');
if showX,set(ax,'XTickLabel',ticklabels);else,set(ax,'XTickLabel',[]);end
end

function [band,med]=bandCurve(ax,x,lo,central,hi,c)
valid=isfinite(x)&isfinite(lo)&isfinite(central)&isfinite(hi);
edges=diff([false;valid;false]);starts=find(edges==1);stops=find(edges==-1)-1;
band=gobjects(1);
for k=1:numel(starts)
    ix=starts(k):stops(k);
    p=fill(ax,[x(ix);flipud(x(ix))],[lo(ix);flipud(hi(ix))],.82+.18*c,'EdgeColor','none');
    if k==1,band=p;else,set(p,'HandleVisibility','off');end
end
med=plot(ax,x,central,'-','Color',c,'LineWidth',1.05);
end

function panel(ax,letter)
text(ax,.009,.95,['(' letter ')'],'Units','normalized','VerticalAlignment','top', ...
    'FontName','Times New Roman','FontSize',9);
end

function validCount(ax,n)
text(ax,.985,.10,sprintf('n = %d–%d',min(n),max(n)),'Units','normalized', ...
    'HorizontalAlignment','right','FontName','Times New Roman','FontSize',7.5,'Color',[.3 .3 .3]);
end

function a=top(v)
if ~isfinite(v)||v<=0,a=1;return;end
p=10^floor(log10(v));a=ceil(v/p*2)/2*p;
end
