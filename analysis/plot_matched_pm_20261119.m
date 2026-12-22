function plot_matched_pm_20261119
o='E:/2026论文3/outputs/汇报材料_20261119/同方案对照';
p=readtable(fullfile(o,'swarm.csv'),'TextType','string','Encoding','UTF-8');
map=interp1([0 .5 1],[.10 .32 .61;.90 .89 .86;.72 .13 .16],linspace(0,1,256));
cities=["长沙","北京"];
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 23 14]);
colormap(f,map); lim=ceil(max(abs(p.sh))/5)*5;
for c=1:2
 ax=axes(f,'Position',[.13+(c-1)*.49 .18 .35 .74]);hold(ax,'on');
 q=p(p.city==c,:);labs=strings(15,1);
 for j=1:15
  v=q(q.rank==j,:);labs(j)=replace(v.feature(1),"O₃","O_3");
  plot(ax,[-lim lim],[j j],':','Color',[.84 .84 .84],'LineWidth',.5);
  [~,~,bins]=unique(floor(v.sh/(2*lim/150)));
  dens=accumarray(bins,1); offset=zeros(height(v),1);
  for b=1:numel(dens)
   id=find(bins==b);offset(id)=((1:numel(id))'-(numel(id)+1)/2)/max(dens)*.72;
  end
  if all(isnan(v.color))
   scatter(ax,v.sh,j+offset,2.3,[.43 .45 .48],'filled');
  else
   scatter(ax,v.sh,j+offset,2.3,v.color,'filled');
  end
 end
 xline(ax,0,'Color',[.30 .30 .30],'LineWidth',.7);
 set(ax,'YDir','reverse','YLim',[.4 15.6],'YTick',1:15,'YTickLabel',labs,'XLim',[-lim lim],'CLim',[0 1],'FontName','宋体','FontSize',9,'TickLength',[.007 .007]);
 title(ax,sprintf('(%c) %s',96+c,cities(c)),'FontWeight','normal','FontSize',12);
 if c==1,xlabel(ax,'对 PM_{2.5} 估计值的贡献（原表尺度）');else,xlabel(ax,'对 PM_{2.5} 估计值的贡献（μg/m^{3}）');end
end
cb=colorbar(ax,'southoutside');cb.Position=[.35 .047 .3 .016];cb.Ticks=[0 1];cb.TickLabels={'低','高'};cb.FontName='宋体';cb.FontSize=9;
exportgraphics(f,fullfile(o,'双城含臭氧SHAP摘要.png'),'Resolution',400);close(f);
t=readtable(fullfile(o,'heat.csv'));
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 23 11]);colormap(f,map);
m=ceil(max(abs(t.avg))*10)/10;
for c=1:2
 ax=axes(f,'Position',[.095+(c-1)*.48 .24 .35 .64]);
 v=t(t.city==c,:);a=nan(5);n=a;
 for i=1:height(v),a(v.rh(i),v.oz(i))=v.avg(i);n(v.rh(i),v.oz(i))=v.n(i);end
 imagesc(ax,a,[-m m]);axis(ax,'xy');hold(ax,'on');
 set(ax,'FontName','宋体','FontSize',10,'XTick',1:5,'XTickLabel',{'Q1','Q2','Q3','Q4','Q5'},'YTick',1:5,'YTickLabel',{'Q1','Q2','Q3','Q4','Q5'},'TickLength',[0 0]);
 for r=1:5
  for b=1:5
   ink=[.1 .1 .1];if abs(a(r,b))>.63*m,ink=[1 1 1];end
   text(ax,b,r+.12,sprintf('%+.2f',a(r,b)),'HorizontalAlignment','center','Color',ink,'FontName','Times New Roman','FontSize',11);
   text(ax,b,r-.18,sprintf('n=%d',n(r,b)),'HorizontalAlignment','center','Color',ink,'FontName','Times New Roman','FontSize',7.7);
  end
 end
 rectangle(ax,'Position',[4.5 4.5 1 1],'EdgeColor',[.1 .1 .1],'LineWidth',1.8);
 title(ax,sprintf('(%c) %s',96+c,cities(c)),'FontWeight','normal','FontSize',12);
 xlabel(ax,'同日 O_3 分位组');ylabel(ax,'相对湿度分位组');
end
cb=colorbar(ax,'southoutside');cb.Position=[.33 .08 .34 .019];cb.FontName='Times New Roman';cb.FontSize=9;
exportgraphics(f,fullfile(o,'双城湿度臭氧交互.png'),'Resolution',400);close(f);
end
