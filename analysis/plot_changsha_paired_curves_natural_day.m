function plot_changsha_paired_curves_natural_day
% Paired absolute attribution at observed RH bin centers, without smoothing.
root=fileparts(fileparts(mfilename('fullpath')));
out=fullfile(root,'outputs','changsha_manuscript_review','day_ahead','rh_diurnal', ...
    'alignment','model_with_accum','refits');
csv=fullfile(out,'自然日21个支持分箱_配对贡献与重训区间.csv');
o=detectImportOptions(csv,'Encoding','UTF-8');
o=setvartype(o,{'period','scheme'},'string');
t=readtable(csv,o);
t=t(t.model==2 & t.period=="holdout" & t.scheme=="RH10" & t.supported==1,:);
assert(height(t)==21 && all(t.n>=30 & t.dates>=10 & t.blocks>=4));

font='宋体';
latin='Times New Roman';
blue=[.06 .34 .55];
orange=[.72 .27 .13];
ink=[.12 .17 .20];
group=["(a) 扩散较好、PM_{2.5} 偏高","(b) 扩散较好、PM_{2.5} 偏低", ...
       "(c) 扩散较差、PM_{2.5} 偏高","(d) 扩散较差、PM_{2.5} 偏低"];
centers=45:10:95;
top=ceil(max(t.rh)/2)*2;
sheet=[17.6 11.1];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 sheet], ...
    'PaperUnits','centimeters','PaperSize',sheet,'PaperPosition',[0 0 sheet]);
cleanup=onCleanup(@() close(f));
caption(f,[.14 .945 .72 .034],'长沙四情景相对湿度与太阳辐射的模型贡献',font,10.6,ink);
caption(f,[.16 .908 .68 .032],'北京时间自然日重建气象 · 2023 年 3 月至 2025 年 2 月',font,8.7,[.41 .45 .48]);
for k=1:4
    pos=[.11+.452*mod(k-1,2) .579-.364*floor((k-1)/2) .376 .253];
    ax=axes(f,'Position',pos,'Box','off','FontName',latin,'FontSize',8.1, ...
        'XColor',ink,'YColor',ink,'LineWidth',.63,'TickDir','out','NextPlot','add');
    rows=t(t.state==k,:);
    middle=(rows.low+rows.high)/2;
    [matched,ix]=ismember(centers,middle);
    humidity=nan(size(centers)); radiation=humidity;
    humidity(matched)=rows.rh(ix(matched));
    radiation(matched)=rows.solar(ix(matched));
    h=plot(ax,centers,humidity,'-o','Color',blue,'MarkerFaceColor','white','LineWidth',1.1,'MarkerSize',4.1);
    s=plot(ax,centers,radiation,'--s','Color',orange,'MarkerFaceColor','white','LineWidth',1.05,'MarkerSize',4.0);
    ax.XLim=[39 101]; ax.XTick=40:10:100;
    ax.YLim=[0 top+.2]; ax.YTick=0:2:top;
    ax.YGrid='on'; ax.GridColor=[.81 .84 .86]; ax.GridAlpha=.45;
    title(ax,group(k),'FontName',font,'FontWeight','normal','FontSize',9.1,'Color',ink);
    if k<=2
        ax.XTickLabel=[];
    end
end
caption(f,[.25 .124 .50 .033],'北京时间自然日平均相对湿度 / %',font,8.7,ink);
key=legend([h s],{'相对湿度','太阳辐射'},'FontName',font,'FontSize',8.4,'Box','off','Orientation','horizontal');
key.Position=[.388 .082 .25 .033];
strip=axes(f,'Position',[.02 .21 .017 .61],'XLim',[0 1],'YLim',[0 1],'Visible','off');
text(strip,.5,.5,'平均 |SHAP| / PM_{2.5} 原表尺度','Rotation',90,'FontName',font,'FontSize',8.6, ...
     'HorizontalAlignment','center','VerticalAlignment','middle','Color',ink,'Clipping','off');
caption(f,[.09 .027 .82 .035],'每个点为同一湿度分箱内同批站点日的平均贡献。记录数及不确定性见配对差图。',font,7.9,[.39 .42 .45]);
stem=fullfile(out,'长沙北京时间自然日_四情景湿度与辐射贡献曲线');
print(f,[stem '.png'],'-dpng','-r600');
exportgraphics(f,[stem '.pdf'],'ContentType','vector','BackgroundColor','white');
end

function caption(f,pos,txt,font,size,color)
annotation(f,'textbox',pos,'String',txt,'FontName',font,'FontSize',size,'Color',color, ...
    'EdgeColor','none','Margin',0,'HorizontalAlignment','center','VerticalAlignment','middle');
end
