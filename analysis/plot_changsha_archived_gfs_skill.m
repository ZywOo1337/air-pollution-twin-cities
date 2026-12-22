function plot_changsha_archived_gfs_skill
% Show P75 onset skill using only archived forecasts and D−2/3 pollution.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'outputs','changsha_manuscript_review','day_ahead','gfs_model');
summary=take(fullfile(out,'原始预报_分过程与全年AP.csv'),{'level','sample','period','model'});
gain=take(fullfile(out,'原始预报_日期块AP增益.csv'),{'level','sample','model','baseline'});
complete=summary.quantile==.75 & summary.sample=="onset_preissue" & summary.period=="all";
summary=summary(complete,:);
mainGain=gain.quantile==.75 & gain.sample=="onset_preissue" & gain.baseline=="persistence_d2";
gain=gain(mainGain,:);
routes=["gfs_only" "gfs_d2" "gfs_d2_change"];
labels={'仅天气预报', '加前期污染浓度', '再加预报日际变化'};
levels=["station" "regional"];
titles={'(a) 站点日双高首日','(b) 区域日双高首日'};

font='宋体'; latin='Times New Roman';
ink=[.13 .17 .21]; muted=[.44 .48 .52]; blue=[.06 .36 .56];
lines=[.91 .93 .94];
common=gain(ismember(gain.model,routes),:);
assert(height(common)==6 && all(isfinite([common.lo95;common.hi95])));
lo=floor(min([-.025;common.lo95])/.05)*.05;
hi=ceil(max([.10;common.hi95])/.05)*.05;
xr=[lo-.012 hi+.012];
ticks=lo:.05:hi;
if numel(ticks)>7, ticks=lo:.10:hi; end

sheet=[18.0 8.3];
f=figure('Visible','off','Color','white','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPosition',[0 0 sheet]);
cleanup=onCleanup(@() close(f));
label(f,[.10 .92 .80 .045],'长沙 GFS 原始预报对 P75 双高首日的识别增益',font,10.7,ink);
for k=1:2
    x=.184+.487*(k-1);
    panel=axes(f,'Position',[x .252 .276 .516],'NextPlot','add','FontSize',8.0, ...
       'FontName',latin,'XLim',xr,'YLim',[.48 3.52],'YTick',[],'YColor','none', ...
       'XColor',ink,'XTick',ticks,'XTickLabelRotation',0,'Box','off','TickDir','out','LineWidth',.64);
    base=summary(summary.level==levels(k)&summary.model=="persistence_d2",:);
    assert(height(base)==1);
    label(f,[x-.043 .820 .361 .041],titles{k},font,9.9,ink);
    label(f,[x-.105 .777 .457 .034],sprintf('%d 条记录，%d 条首日记录，基准 AP %.3f', ...
        base.n,base.events,base.AP),font,8.1,muted);
    xline(panel,0,'--','Color',muted,'LineWidth',.7);
    for y=[1.5 2.5], yline(panel,y,':','Color',lines,'LineWidth',.65); end
    for j=1:numel(routes)
        y=4-j;
        row=common(common.level==levels(k)&common.model==routes(j),:);
        point=summary(summary.level==levels(k)&summary.model==routes(j),:);
        assert(height(row)==1 && height(point)==1 && abs(point.AP-base.AP-row.diff_AP)<1e-7);
        plot(panel,[row.lo95 row.hi95],[y y],'-','Color',blue,'LineWidth',1.1);
        plot(panel,row.diff_AP,y,'o','Color',blue,'MarkerFaceColor',blue,'MarkerSize',4.6);
        if k==1
            text(panel,xr(1)-.013,y,labels{j},'FontName',font,'FontSize',7.7, ...
                 'Color',ink,'HorizontalAlignment','right','VerticalAlignment','middle','Clipping','off');
        end
        text(panel,xr(2)+.014,y,sprintf('%.3f',point.AP),'FontName',latin,'FontSize',8.2, ...
             'Color',ink,'HorizontalAlignment','left','VerticalAlignment','middle','Clipping','off');
    end
    text(panel,xr(2)+.014,3.38,'AP','FontName',latin,'FontSize',8.2,'Color',ink,'Clipping','off');
end
label(f,[.13 .129 .74 .050],'相对于目标日前第 2 天浓度基准的 AP 增量',font,8.6,ink);
label(f,[.04 .043 .92 .052], ...
   '2023 年 3 月至 2025 年 2 月。原始天气预报取前一日 06:00 UTC 时次，横线为 14 日日期块 95% 区间。', ...
   font,7.7,muted);
stem=fullfile(out,'长沙GFS原始预报_P75双高首日识别增益');
print(f,[stem '.png'],'-dpng','-r600');
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function t=take(path,textVars)
o=detectImportOptions(path,'Encoding','UTF-8');
o=setvartype(o,textVars,'string');
t=readtable(path,o);
end

function label(f,pos,txt,font,size,color)
annotation(f,'textbox',pos,'String',txt,'FontName',font,'FontSize',size,'Color',color, ...
 'EdgeColor','none','Margin',0,'HorizontalAlignment','center','VerticalAlignment','middle');
end
