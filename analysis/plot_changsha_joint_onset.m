function plot_changsha_joint_onset
root = fileparts(fileparts(mfilename('fullpath')));
folder = fullfile(root,'outputs','changsha_manuscript_review','day_ahead','onset');
data = readtable(fullfile(folder,'双高首日及延续_等负担与历史阈值.csv'), ...
    'Encoding','UTF-8','TextType','string');
data = data(data.quantile=="P75" & data.protocol=="matched_burden",:);
scales = ["station","regional_3_of_at_least_7"];
rules = ["past_day_season","prior_date_archived"];
populations = ["onset","continuation","onset_after_two_clear"];
title = ["(a) 站点日 · 相同 5% 提示量","(b) 区域日 · 相同 10% 提示量"];
names = ["首日","延续日","连续两日未达双高后的首日"];
old = "season_weather";
newer = "same_day_weather_lags";
font = '宋体';
ink = [.11 .16 .20];
grey = [.42 .47 .51];
blue = [.10 .34 .56];
brick = [.70 .25 .11];
sheet = [17.8 8.5];
f = figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPositionMode','manual','PaperPosition',[0 0 sheet]);
byebye = onCleanup(@() close(f));
subtitle(f,[.08 .923 .84 .047],'长沙 P75 双高首日与延续日的识别表现',font,10.8,ink);
for pp=1:2
    x = .24+.42*(pp-1);
    subtitle(f,[x-.09 .772 .468 .065],title(pp),font,9.5,ink);
    ax = axes(f,'Position',[x .241 .282 .485],'FontName','Times New Roman','FontSize',8.4, ...
        'Box','off','TickDir','out','LineWidth',.6,'XColor',ink,'YColor','none','YLim',[.5 3.5], ...
        'XLim',[0 100],'XTick',0:25:100,'YTick',[]);
    hold(ax,'on');
    for yy=1:numel(populations)
        flag = data.scale==scales(pp) & data.threshold_rule==rules(pp) & data.population==populations(yy);
        a = data(flag&data.method==old,:);
        b = data(flag&data.method==newer,:);
        assert(height(a)==1 && height(b)==1 && a.all_alerts==b.all_alerts);
        y = 4-yy;
        text(ax,-4,y,names(yy),'FontName',font,'FontSize',8.4,'Color',ink,'Clipping','off', ...
            'HorizontalAlignment','right','VerticalAlignment','middle');
        plot(ax,100*[a.recall b.recall],[y y],'-','Color',[.68 .71 .73],'LineWidth',.9);
        plot(ax,100*a.recall,y,'o','Color',blue,'MarkerFaceColor',blue,'MarkerSize',4.8);
        plot(ax,100*b.recall,y,'s','Color',brick,'MarkerFaceColor',brick,'MarkerSize',4.8);
        text(ax,2,y+.21,sprintf('n = %d',a.population_positive),'FontName','Times New Roman', ...
            'FontSize',7.6,'Color',grey,'VerticalAlignment','bottom');
    end
    xlabel(ax,'召回率 / %','FontName',font,'FontSize',8.7);
end
anchor = axes(f,'Position',[.261 .844 .54 .04],'Visible','off','XLim',[0 1],'YLim',[0 1]);
hold(anchor,'on');
plot(anchor,.055,.48,'o','Color',blue,'MarkerFaceColor',blue,'MarkerSize',4.6);
text(anchor,.09,.48,'原分季气象模型','FontName',font,'FontSize',8.7,'Color',ink,'VerticalAlignment','middle');
plot(anchor,.51,.48,'s','Color',brick,'MarkerFaceColor',brick,'MarkerSize',4.6);
text(anchor,.545,.48,'当日气象与前两日污染浓度','FontName',font,'FontSize',8.7,'Color',ink,'VerticalAlignment','middle');
subtitle(f,[.055 .067 .89 .065], ...
    '首日要求前一日可判定且未达双高。区域双高要求至少 7 站有效，至少 3 站同日双高。',font,8,grey);
stem = fullfile(folder,'长沙双高首日与延续日_同提示负担对比');
print(f,[stem '.png'],'-dpng','-r600');
annotation(f,'rectangle',[.012 .012 .976 .976],'EdgeColor','w','LineWidth',.1);
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function subtitle(f,position,content,font,size,c)
annotation(f,'textbox',position,'String',content,'LineStyle','none','Margin',0, ...
    'FontName',font,'FontSize',size,'Color',c,'HorizontalAlignment','center','VerticalAlignment','middle');
end
