function plot_changsha_twelfth_validation(predictions, model, modelLabel, outputPath)
% Render the validation and scenario error distributions for one frozen model.
arguments
    predictions (1,1) string
    model (1,1) string
    modelLabel (1,1) string
    outputPath (1,1) string
end

root=fileparts(fileparts(mfilename('fullpath')));
data=readtable(predictions,'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
groups=readtable(fullfile(root,'outputs','changsha_four_states_20261120','全部站点日四情景.csv'), ...
    'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
assert(height(data)==7304 && height(unique(data(:,{'Site','Date'})))==7304);
assert(numel(unique(data.Site))==10 && numel(unique(data.Date))==731);
[found,idx]=ismember(data.source_excel_row,groups.source_excel_row);
assert(all(found) && isequal(data.CPM,groups.CPM(idx)) && ...
    isequal(data.Site,groups.Site(idx)) && isequal(data.Date,groups.Date(idx)));
state=groups.state(idx);
assert(isequal(accumarray(state,1),[742;3097;1353;2112]));
if ismember('state',data.Properties.VariableNames)
    assert(isequal(data.state,state));
end
assert(ismember(model,string(data.Properties.VariableNames)));
observed=data.CPM;
predicted=data.(model);
assert(isnumeric(predicted) && all(isfinite([observed;predicted])));
error=predicted-observed;
r2=1-sum(error.^2)/sum((observed-mean(observed)).^2);
mae=mean(abs(error));
rmse=sqrt(mean(error.^2));
fprintf('Holdout N=%d, R2=%.8f, MAE=%.8f, RMSE=%.8f\n',height(data),r2,mae,rmse);

shape=[19.6 9.05];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup=onCleanup(@() close(f));
font='宋体';
ink=[.16 .19 .20];
grey=[.44 .48 .50];
navy=[.11 .32 .48];
rust=[.63 .30 .18];
names=["扩散较好、PM_{2.5} 偏高","扩散较好、PM_{2.5} 偏低", ...
       "扩散较差、PM_{2.5} 偏高","扩散较差、PM_{2.5} 偏低"];
annotation(f,'textbox',[.06 .911 .88 .063],'String',modelLabel+"  |  2023.03—2025.02  |  7,304 条站点日", ...
    'FitBoxToText','off','EdgeColor','none','FontName',font,'FontSize',10.6, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','Color',ink);

ax=axes(f,'Position',[.090 .195 .346 .639]);
styleAxes(ax,ink);
scale=@(x) sign(x).*sqrt(abs(x));
xs=scale(observed);
ys=scale(predicted);
upper=max(20.4,max([xs;ys])+.45);
lower=min(-.42,min([xs;ys])-.35);
edges=linspace(lower,upper,54);
[bins,~,~,ix,iy]=histcounts2(xs,ys,edges,edges);
assert(sum(bins,'all')==height(data));
counts=bins(sub2ind(size(bins),ix,iy));
[counts,order]=sort(counts);
maxCount=max(counts);
assert(min(counts)>=1);
fprintf('Density grid: 53 x 53, N=%d, occupied=%d, largest bin=%d\n', ...
    sum(bins,'all'),nnz(bins),maxCount);
densityMap=interp1([0 .5 1],[.62 .76 .81;.20 .52 .65;.015 .22 .39],linspace(0,1,256));
colormap(ax,densityMap);
clim(ax,[0 log10(max(maxCount,2))]);
scatter(ax,xs(order),ys(order),5.9,log10(counts),'filled','MarkerEdgeColor','none');
plot(ax,[lower upper],[lower upper],'--','LineWidth',.82,'Color',grey);
t=[0 10 25 50 100 200 400 625 900];
negative=-[100 25 10 1];
if min([observed;predicted])<-1
    t=[negative t];
end
t=t(scale(t)>=lower & scale(t)<=upper);
set(ax,'XLim',[lower upper],'YLim',[lower upper],'DataAspectRatio',[1 1 1], ...
    'XTick',scale(t),'YTick',scale(t),'XTickLabel',string(t),'YTickLabel',string(t));
xlabel(ax,'实测 PM_{2.5}（原表尺度）','FontName',font,'FontSize',9.2);
ylabel(ax,'估计 PM_{2.5}（原表尺度）','FontName',font,'FontSize',9.2);
title(ax,'(a) 实测值与估计值','FontName',font,'FontSize',10.5,'FontWeight','normal');
text(ax,.054,.947,sprintf('R^{2} = %.3f\nMAE = %.2f\nRMSE = %.2f',r2,mae,rmse), ...
    'Units','normalized','FontName','Times New Roman','FontSize',9.6, ...
    'VerticalAlignment','top','Color',ink);
text(ax,.79,.858,'1:1','Units','normalized','FontName','Times New Roman', ...
    'FontSize',9,'Color',grey,'Rotation',45);

leftPosition=ax.Position;
cb=colorbar(ax);
cb.Position=[.427 .263 .0105 .477];
ax.Position=leftPosition;
countTicks=sort([10.^(0:floor(log10(maxCount))) 3*10.^(0:floor(log10(maxCount)))]);
countTicks=countTicks(countTicks<=maxCount);
if maxCount/countTicks(end)>=1.5
    countTicks(end+1)=maxCount;
end
set(cb,'Ticks',log10(countTicks),'TickLabels',string(countTicks), ...
    'FontName','Times New Roman','FontSize',8,'Color',ink,'LineWidth',.55,'TickDirection','out');
annotation(f,'textbox',[.415 .752 .065 .063],'String','每格条数', ...
    'FitBoxToText','off','Margin',0,'EdgeColor','none','FontName',font,'FontSize',7.4, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','Color',ink);

bx=axes(f,'Position',[.637 .195 .277 .639]);
styleAxes(bx,ink);
q=zeros(4,5);
bias=zeros(4,1);
for k=1:4
    selected=error(state==k);
    q(k,:)=quantile(selected,[.05 .25 .50 .75 .95]);
    bias(k)=mean(selected);
    fprintf('State=%d, N=%d, P05=%.3f, P25=%.3f, Median=%.3f, P75=%.3f, P95=%.3f, Bias=%+.3f\n', ...
        k,numel(selected),q(k,:),bias(k));
end
leftEdge=10*floor((min([q(:,1);bias;0])-2)/10);
rightEdge=10*ceil((max([q(:,5);bias;0])+2)/10);
span=rightEdge-leftEdge;
tickStep=10;
if span>70
    tickStep=20;
end
if span>180
    tickStep=40;
end
xline(bx,0,'--','Color',grey,'LineWidth',.75);
for k=1:4
    y=5-k;
    color=navy;
    if mod(k,2)==1
        color=rust;
    end
    plot(bx,q(k,[1 5]),[y y],'-','Color',grey,'LineWidth',.85);
    for x=q(k,[1 5])
        plot(bx,[x x],y+[-.075 .075],'-','Color',grey,'LineWidth',.75);
    end
    patch(bx,q(k,[2 4 4 2]),y+[-.15 -.15 .15 .15],.78+.22*color, ...
        'EdgeColor',color,'LineWidth',.8);
    plot(bx,q(k,3)*[1 1],y+[-.15 .15],'-','Color',color,'LineWidth',1.05);
    plot(bx,bias(k),y,'d','Color',color,'MarkerFaceColor',color,'MarkerSize',4.5);
    text(bx,leftEdge-.038*span,y,names(k),'HorizontalAlignment','right','VerticalAlignment','middle', ...
        'FontName',font,'FontSize',8.55,'Clipping','off','Color',ink);
    text(bx,rightEdge+.158*span,y,sprintf('%+.1f',bias(k)), ...
        'HorizontalAlignment','center','VerticalAlignment','middle','FontName','Times New Roman', ...
        'FontSize',9.2,'Clipping','off','Color',color);
end
text(bx,rightEdge+.158*span,4.50,'平均偏差','HorizontalAlignment','center', ...
    'FontName',font,'FontSize',8.1,'Color',ink,'Clipping','off');
ticks=(tickStep*ceil(leftEdge/tickStep)):tickStep:rightEdge;
set(bx,'XLim',[leftEdge rightEdge],'YLim',[.5 4.72],'XTick',ticks,'YTick',[]);
xlabel(bx,'估计值减实测值（原表尺度）','FontName',font,'FontSize',9.2);
title(bx,'(b) 同一模型在四种情景中的误差','FontName',font,'FontSize',10.5,'FontWeight','normal');

annotation(f,'textbox',[.057 .014 .440 .062], ...
    'String',{'双轴按平方根间距绘制，刻度标示原值。','密度为 53 × 53 等宽网格内的站点日计数，色标采用对数间距。'}, ...
    'FitBoxToText','off','EdgeColor','none','FontName',font,'FontSize',7.5, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','Color',grey);
annotation(f,'textbox',[.524 .016 .464 .052],'String','横线为第 5～95 百分位，箱体为中间 50%，竖线为中位数，菱形为均值。', ...
    'FitBoxToText','off','EdgeColor','none','FontName',font,'FontSize',7.5, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','Color',grey);

folder=fileparts(outputPath);
if strlength(folder)>0 && ~isfolder(folder)
    mkdir(folder);
end
print(f,outputPath+".png",'-dpng','-r600');
exportgraphics(f,outputPath+".pdf",'ContentType','vector');
savefig(f,outputPath+".fig");
end

function styleAxes(a,ink)
set(a,'FontName','Times New Roman','FontSize',9,'Color','w','XColor',ink,'YColor',ink, ...
    'LineWidth',.65,'Box','off','TickDir','out','TickLength',[.011 .011],'Layer','top');
hold(a,'on');
end
