function plot_changsha_factor_switch
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'outputs','changsha_factor_switch');
deliver = fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','先筛因子再检验交点');
if ~isfolder(deliver), mkdir(deliver); end
read = @(file) readtable(fullfile(out,file),'TextType','string','Encoding','UTF-8','VariableNamingRule','preserve');
r = read('rank.csv'); c = read('curves.csv'); h = read('crossings.csv');
groups = ["扩散较好 · PM_{2.5}偏高","扩散较好 · PM_{2.5}偏低","扩散较差 · PM_{2.5}偏高","扩散较差 · PM_{2.5}偏低"];
names = ["气温","相对湿度","近地面风向","边界层高度"];
colors = [.78 .27 .08; .02 .39 .63; .06 .48 .33; .48 .31 .61];
markers = {'o','s','^','d'};
font = '宋体';
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 20.3 15.2]);
t=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
for k=1:4
  ax=nexttile(t); hold(ax,'on');
  v=c(c.state==k,:); p=v.ok==1; x=v.x;
  y=v.value_a; z=v.value_b; y(~p)=nan;z(~p)=nan;
  ia=find(names==v.a(1)); ib=find(names==v.b(1));
  plot(ax,x,y,'-','Marker',markers{ia},'Color',colors(ia,:),'MarkerFaceColor',colors(ia,:),'LineWidth',1.45,'MarkerSize',4.4);
  plot(ax,x,z,'--','Marker',markers{ib},'Color',colors(ib,:),'MarkerFaceColor','w','LineWidth',1.45,'MarkerSize',4.6);
  yline(ax,0,'-','Color',[.82 .82 .82]);
  for m=1:4
    use=p & v.first==names(m);
    plot(ax,x(use),repmat(-.9,sum(use),1),'LineStyle','none','Marker',markers{m},'Color',colors(m,:),'MarkerFaceColor',colors(m,:),'MarkerSize',5.5);
  end
  cand=h.x(h.state==k);
  if ~isempty(cand)
    plot(ax,cand,interp1(x(p),y(p),cand),'kd','MarkerFaceColor','w','MarkerSize',6.7,'LineWidth',1.1);
  end
  xlim(ax,[10 195]);ylim(ax,[-1.65 10.4]);xticks(ax,25:25:175);
  yticks(ax,[-.9 0 2 4 6 8 10]);yticklabels(ax,{'首位','0','2','4','6','8','10'});
  set(ax,'FontName',font,'FontSize',9.5,'TickDir','out','Box','off','YGrid','on','GridAlpha',.1);
  title(ax,sprintf('(%c) %s',96+k,groups(k)),'FontName',font,'FontWeight','normal','FontSize',11);
end
for m=1:4
 ll(m)=plot(ax,nan,nan,'LineStyle','none','Marker',markers{m},'Color',colors(m,:),'MarkerFaceColor',colors(m,:),'MarkerSize',6);
end
ll(5)=plot(ax,nan,nan,'kd','MarkerFaceColor','w','MarkerSize',6.5);
L=legend(ax,ll,[names "候选交点"],'Orientation','horizontal','Box','off','FontName',font,'FontSize',10);
L.Layout.Tile='north';
xlabel(t,'同日 O_3 浓度（原表尺度）','FontName',font,'FontSize',11);
ylabel(t,'对 PM_{2.5} 预测的平均 |SHAP|（原表尺度）','FontName',font,'FontSize',11);
savefigs(f,deliver,'图2_沿臭氧浓度的因子贡献与首位变化');

% Fixed row order, shared colour scale, exact cell values for all weather factors.
v=r(r.period=="验证期" & isfinite(r.rank_weather),:);
[features,~,idx]=unique(v.feature);
M=nan(numel(features),4);
M(sub2ind(size(M),idx,v.state))=v.mean_abs;
[~,order]=sort(mean(M,2),'descend'); M=M(order,:);features=features(order);
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 16 13.1]);
ax=axes(f,'Position',[.23 .12 .72 .77]);imagesc(ax,M);
map=interp1([0 .5 1],[.96 .97 .95;.44 .73 .73;.03 .27 .36],linspace(0,1,256));
colormap(ax,map);clim(ax,[0 6]);
set(ax,'XTick',1:4,'XTickLabel',{'较好 / 高','较好 / 低','较差 / 高','较差 / 低'},'YTick',1:numel(features),'YTickLabel',features,...
    'XAxisLocation','top','FontName',font,'FontSize',10.5,'TickLength',[0 0],'Box','off');
title(ax,'扩散条件 / PM_{2.5} 相对水平','FontName',font,'FontWeight','normal','FontSize',11);
for i=1:size(M,1)
 for k=1:4
   col=[.12 .12 .12]; if M(i,k)>3.7,col=[1 1 1];end
   text(ax,k,i,sprintf('%.2f',M(i,k)),'HorizontalAlignment','center','Color',col,'FontName','Times New Roman','FontSize',10.5);
 end
end
cb=colorbar(ax,'southoutside');cb.Label.String='验证期平均 |SHAP|（原表尺度）';cb.FontName=font;cb.FontSize=10;
savefigs(f,deliver,'图1_四种情景的气象因子贡献排序');
end

function savefigs(f,path,name)
exportgraphics(f,fullfile(path,[name '.png']),'Resolution',360);
exportgraphics(f,fullfile(path,[name '.pdf']),'ContentType','vector');
close(f);
end
