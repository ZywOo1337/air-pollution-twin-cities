function plot_changsha_day_ahead_onset
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','day_ahead');
score = import(folder,'提前日_AP逐年与分过程.csv',{'period','level','quantile','cohort','model'});
diff = import(folder,'提前日_AP日期块区间.csv',{'level','quantile','cohort','model','baseline'});
score = score(score.quantile=="P75" & score.cohort=="onset_risk" & score.period=="all",:);
diff = diff(diff.quantile=="P75" & diff.cohort=="onset_risk" & diff.baseline=="persistence_d1",:);

ids = ["persistence_d1","past_weather","past_pollution","past_both","past_both_delay","special_onset"];
names = ["前一日浓度持续性","仅前期气象","仅前期污染","前期气象与污染", ...
    "前期气象与污染（滞后至少两日）","首日专门模型"];
levels = ["station","regional"];
panel = ["(a) 站点日","(b) 区域日"];
ink = [.11 .15 .19];
grey = [.43 .47 .51];
light = [.88 .90 .92];
steel = [.16 .34 .53];
brick = [.69 .27 .13];
font = '宋体';
latin = 'Times New Roman';
sheet = [18.3 9.6];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPositionMode','manual','PaperPosition',[0 0 sheet]);
protect = onCleanup(@() close(f));
caption(f,[.06 .939 .88 .036],'长沙 P75 双高首日的提前识别',font,11.2,ink);
for c=1:2
    xx = .299 + .359*(c-1);
    part = score(score.level==levels(c),:);
    contrast = diff(diff.level==levels(c),:);
    baseline = part(part.model==ids(1),:);
    assert(height(baseline)==1);
    title = sprintf('%s　n = %d，首日 %d',panel(c),baseline.n,baseline.events);
    caption(f,[xx-.049 .844 .350 .048],title,font,9.3,ink);
    ax = axes(f,'Position',[xx .263 .225 .469],'FontName',latin,'FontSize',8.5, ...
        'Box','off','TickDir','out','LineWidth',.63,'XColor',ink,'YColor','none', ...
        'XLim',[-.182 .126],'YLim',[.58 6.48],'XTick',[-.15 -.10 -.05 0 .05 .10], ...
        'XTickLabel',{'-0.15','-0.10','-0.05','0','0.05','0.10'},'XTickLabelRotation',0,'YTick',[]);
    hold(ax,'on');
    for yy=1.5:5.5
        yline(ax,yy,':','Color',light,'LineWidth',.62);
    end
    xline(ax,0,'--','Color',grey,'LineWidth',.72);
    text(ax,.174,6.58,'AP', 'HorizontalAlignment','right','VerticalAlignment','bottom', ...
        'FontName',latin,'FontSize',8.5,'Color',ink,'Clipping','off');
    for j=1:numel(ids)
        row = part(part.model==ids(j),:);
        assert(height(row)==1 && row.n==baseline.n && row.events==baseline.events);
        y = numel(ids)+1-j;
        if c==1
            text(ax,-.201,y,names(j),'HorizontalAlignment','right','VerticalAlignment','middle', ...
                'Color',ink,'FontName',font,'FontSize',8.7,'Clipping','off');
        end
        text(ax,.174,y,sprintf('%.3f',row.AP),'HorizontalAlignment','right','VerticalAlignment','middle', ...
            'FontName',latin,'FontSize',8.7,'Color',ink,'Clipping','off');
        if j==1
            plot(ax,0,y,'o','Color',grey,'MarkerFaceColor','w','MarkerSize',4.7);
            continue
        end
        stat = contrast(contrast.model==ids(j),:);
        assert(height(stat)==1 && abs(row.AP-baseline.AP-stat.mean)<1e-7);
        color = steel;
        marker = 'o';
        if j==5
            color = brick;
            marker = 's';
        end
        plot(ax,[stat.lo95 stat.hi95],[y y],'-','Color',color,'LineWidth',1.0);
        for endpoint=[stat.lo95 stat.hi95]
            plot(ax,[endpoint endpoint],y+[-.075 .075],'-','Color',color,'LineWidth',.9);
        end
        plot(ax,stat.mean,y,marker,'Color',color,'MarkerFaceColor',color,'MarkerSize',4.45);
    end
    xlabel(ax,'相对前一日浓度持续性的 AP 差值','FontName',font,'FontSize',8.3);
end
caption(f,[.045 .085 .91 .044], ...
    '站点日为 2018–2024 研究年，区域日为 2020–2024 研究年。区域双高要求 7 站以上有效且至少 3 站双高。',font,8.0,grey);
caption(f,[.045 .050 .91 .041], ...
    '横线为 14 日日期块 95% 区间。气象按原表日期取滞后，部分变量跨北京时间日界线。',font,8.2,grey);
stem = fullfile(folder,'长沙P75双高首日_提前识别方法比较');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function value = import(folder,file,columns)
path = fullfile(folder,file);
options = detectImportOptions(path,'Encoding','UTF-8');
options = setvartype(options,columns,'string');
value = readtable(path,options);
end

function caption(f,position,content,font,size,c)
annotation(f,'textbox',position,'String',content,'LineStyle','none','Margin',0, ...
    'FontName',font,'FontSize',size,'Color',c,'HorizontalAlignment','center','VerticalAlignment','middle');
end
