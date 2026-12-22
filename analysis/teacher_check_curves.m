function teacher_check_curves
out='E:/2026论文3/outputs/导师方案核对_20261119'; base=fullfile(out,'重抽样');
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 20 12]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
names=["长沙","北京"];fields=["Day_RH","CO3"]; colors=[.14 .35 .57;.64 .22 .12];
for j=1:2
 for c=1:2
  name=names(c);g=readtable(fullfile(base,name+"_曲线.csv"),'TextType','string','Encoding','UTF-8');
  r=readtable(fullfile(base,name+"_零点.csv"),'TextType','string','Encoding','UTF-8');
  g=g(g.bins==20 & g.field==fields(j),:);r=r(r.bins==20 & r.field==fields(j),:);
  ax=nexttile; hold(ax,'on');xlim(ax,[min(g.x) max(g.x)]);
  delta=max(.4,.12*range(g.y));yl=[min([0;g.y])-delta max([0;g.y])+delta];ylim(ax,yl)
  for k=1:height(r)
   if r.matches(k)>=80
    patch(ax,[r.lo(k) r.hi(k) r.hi(k) r.lo(k)],[yl(1) yl(1) yl(2) yl(2)], [.89 .92 .95],'EdgeColor','none');
   end
  end
  yline(ax,0,':','Color',[.3 .3 .3]);plot(ax,g.x,g.y,'-o','LineWidth',1.4,'MarkerSize',3.3,'Color',colors(c,:),'MarkerFaceColor','white');
  plot(ax,r.root,zeros(size(r.root)),'d','MarkerSize',5,'MarkerEdgeColor','black','MarkerFaceColor','white');
  set(ax,'FontName','宋体','FontSize',9,'Box','off','TickDir','out');
  title(ax,"("+string(char(96+(j-1)*2+c))+") "+name,'FontWeight','normal');
  if j==1,xlabel(ax,'相对湿度 / %');elseif c==1,xlabel(ax,'同日 O_3（原表尺度）');else,xlabel(ax,'同日 O_3 / (μg·m^{-3})');end
  if c==1,ylabel(ax,'PM_{2.5} 主效应（原表尺度）');else,ylabel(ax,'PM_{2.5} 主效应 / (μg·m^{-3})');end
 end
end
exportgraphics(f,fullfile(out,'两市条件模型零交叉.png'),'Resolution',400);
close(f);
end
