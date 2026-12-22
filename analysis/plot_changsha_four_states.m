function plot_changsha_four_states
out='E:/2026论文3/outputs/changsha_four_states_20261120';
d=readtable(fullfile(out,'两条曲线与样本支持.csv'),'TextType','string','Encoding','UTF-8');
r=readtable(fullfile(out,'候选交点核验.csv'),'TextType','string','Encoding','UTF-8');
ng=readtable(fullfile(out,'四情景样本与贡献.csv'),'TextType','string','Encoding','UTF-8');
group=["扩散较好  ·  PM_{2.5}偏高","扩散较好  ·  PM_{2.5}偏低","扩散较差  ·  PM_{2.5}偏高","扩散较差  ·  PM_{2.5}偏低"];
for mode=[1 3]
 key="CO3";xl='同日 O_3 浓度（原表尺度）';
 sub=d(d.axis==key,:);blue=[.04 .36 .64];orange=[.8 .27 .04];
 if mode==3,v1='RH';v2='SSR';yl='平均 SHAP 值（原表尺度）';else,v1='absRH';v2='absSSR';yl='平均 |SHAP|（原表尺度）';end
 ys=[sub.(v1)(sub.ok==1);sub.(v2)(sub.ok==1)];m=max(ys);low=min([0;ys]);pad=max(.25,(m-low)*.1);
 f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 21 15.4]);
 t=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
 for k=1:4
  ax=nexttile(t);hold(ax,'on');v=sub(sub.state==k,:);y1=v.(v1);y2=v.(v2);bad=v.ok==0;y1(bad)=nan;y2(bad)=nan;
  if mode==3,yline(ax,0,':','Color',[.4 .4 .4],'HandleVisibility','off');end
  l1=plot(ax,v.x,y1,'-o','Color',blue,'MarkerFaceColor',blue,'MarkerSize',4.4,'LineWidth',1.45);
  l2=plot(ax,v.x,y2,'--s','Color',orange,'MarkerFaceColor','white','MarkerSize',4.4,'LineWidth',1.45);
  if ~isempty(r) && ismember('form',r.Properties.VariableNames)
   tag="magnitude";if mode==3,tag="signed";end
   pts=r(r.state==k & r.axis==key & r.form==tag,:);
   for j=1:height(pts)
    pos=pts.point(j);hy=interp1(v.x(~bad),y1(~bad),pos);
    col='white';if strcmpi(string(pts.stable(j)),'true') || strcmp(string(pts.stable(j)),'1'),col='black';end
    plot(ax,pos,hy,'d','MarkerFaceColor',col,'MarkerEdgeColor','k','MarkerSize',6,'HandleVisibility','off');
   end
  end
  xplot=sub.x(sub.ok==1);
  xmin=max(0,min(xplot)-.06*range(xplot));xmax=max(xplot)+.07*range(xplot);
  xlim(ax,[xmin xmax]);ylim(ax,[low-pad*(mode==3),m+pad]);
  set(ax,'FontName','宋体','FontSize',10,'TickDir','out','Box','off','LineWidth',.7,'YGrid','on','GridAlpha',.13);
  title(ax,sprintf('(%c) %s   n = %d',96+k,group(k),ng.test_n(k)),'FontName','宋体','FontSize',10.5,'FontWeight','normal');
 end
 xlabel(t,xl,'FontName','宋体','FontSize',11);ylabel(t,yl,'FontName','宋体','FontSize',11);
 leg=legend(ax,[l1 l2],{'相对湿度 RH','太阳辐射'},'FontName','宋体','FontSize',10,'Orientation','horizontal','Box','off');
 leg.Layout.Tile='north';
 names=["图1_沿臭氧浓度的四情景贡献强度","","图S1_沿臭氧浓度的有符号贡献"];
 exportgraphics(f,fullfile(out,names(mode)+".png"),'Resolution',400);
 exportgraphics(f,fullfile(out,names(mode)+".pdf"),'ContentType','vector');close(f);
end
end
