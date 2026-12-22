function plot_meeting_cs_contributions
root='E:/2026论文3';src=fullfile(root,'outputs/changsha_optimization_20261112/论文图_v3/Fig02b_季节条件选路_气象类别原生贡献_绘图数值.csv');
o=detectImportOptions(src,'Encoding','UTF-8');t=readtable(src,o);for k=1:width(t),if iscell(t.(k)),t.(k)=string(t.(k));end,end
codes=["SPR-C1","SPR-C2","SPR-C3","SUM-C1","SUM-C2","AUT-C1","AUT-C2","AUT-C3","WIN-C1","WIN-C2","WIN-C3"];
labs=["春C1","春C2","春C3","夏C1","夏C2","秋C1","秋C2","秋C3","冬C1","冬C2","冬C3"];
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 17 13.6],'PaperUnits','centimeters','PaperSize',[17 13.6],'PaperPosition',[0 0 17 13.6],'Renderer','painters');
for j=1:2
 if j==1,target="CPM";y=.57;ttl='(a) PM_{2.5}';else,target="CO3";y=.16;ttl='(b) O_3';end
 z=t(t.target==target,:);selected=unique(z.feature_group(z.weather_rank>=1 & z.weather_rank<=3),'stable');
 vals=nan(numel(selected),11);ranks=vals;
 for a=1:numel(selected),for b=1:11
  v=z(z.feature_group==selected(a)&z.Regime_code==codes(b),:);assert(height(v)==1);vals(a,b)=v.share_of_all_26_groups_pct;ranks(a,b)=v.weather_rank;
 end,end
 ax=axes(f,'Position',[.29 y .60 .28]);imagesc(ax,vals,[0 30]);set(ax,'XTick',1:11,'XTickLabel',labs,'YTick',1:numel(selected),'YTickLabel',selected,'FontName','宋体','FontSize',7.3,'TickLength',[0 0],'YDir','reverse');
 map=interp1([0 .45 1],[1 .98 .88;.93 .53 .17;.62 .04 .10],linspace(0,1,256));colormap(ax,map);hold(ax,'on');
 for a=1:numel(selected),for b=1:11
  if ranks(a,b)<=3
   col=[0 0 0];if vals(a,b)>17,col=[1 1 1];end
   text(ax,b,a,sprintf('%.1f',vals(a,b)),'FontName','Times New Roman','FontSize',7.3,'HorizontalAlignment','center','Color',col);
   if ranks(a,b)==1,rectangle(ax,'Position',[b-.45 a-.44 .9 .88],'EdgeColor',[0 0 0],'LineWidth',.9);end
  end
 end,end
 title(ax,ttl,'FontName','Times New Roman','FontWeight','normal','FontSize',10);
end
cb=colorbar(ax,'Position',[.92 .16 .016 .69]);cb.Label.String='占全部26组平均绝对贡献之和 / %';cb.Label.FontName='宋体';cb.FontSize=8;
annotation(f,'textbox',[.29 .025 .64 .07],'String','数字为天气组前三名，黑框标第一；仅显示前三名变量组并集。时间与站点仍计入分母。','FontName','宋体','FontSize',7.5,'EdgeColor','none');
out=fullfile(root,'outputs/汇报材料_20261118/长沙类别贡献_汇报图');drawnow;print(f,[out '.png'],'-dpng','-r600');print(f,[out '.pdf'],'-dpdf','-painters');savefig(f,[out '.fig']);close(f);
end
