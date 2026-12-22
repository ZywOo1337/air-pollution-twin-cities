function plot_changsha_model_comparison
% Common 2023–2025 holdout, including the separate prior-pollution benchmark.
root=fileparts(fileparts(mfilename('fullpath')));
folder=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','模型优化');
data=readtable(fullfile(folder,'全部方案_同样本验证及配对区间.csv'),'Encoding','UTF-8','TextType','string');
font='宋体';
names=["baseline","retuned","weather_history","old_gases","gas_history","previous_day","pollution_memory"];
labels=["原图模型","原变量重调","加入前期气象","原版加入三种气体", ...
    "前期气象加三种气体","前一天 PM_{2.5} 观测","加入前期污染背景"];
palette=[.49 .51 .53;.40 .53 .67;.03 .36 .57;.67 .44 .31;.70 .32 .13;.65 .66 .67;.37 .30 .55];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 19.6 11]);
a=axes(f,'Position',[.25 .17 .266 .66],'FontName','Times New Roman','FontSize',9,'Box','off', ...
    'TickDir','out','LineWidth',.62,'TickLength',[.012 .012]);
hold(a,'on');
tot=data(data.scope=="全部",:);
maxRmse=max(tot.RMSE);
showMax=5*ceil((maxRmse+2)/5);
for j=1:numel(names)
    row=tot(tot.model==names(j),:);
    z=numel(names)+1-j;
    v=row.RMSE;
    patch(a,[0 v v 0],z+[-.20 -.20 .20 .20],palette(j,:),'EdgeColor','none');
    text(a,v+.40,z,sprintf('%.2f',v),'FontName','Times New Roman','FontSize',8.8);
    text(a,-.65,z,labels(j),'HorizontalAlignment','right','FontName',font, ...
        'FontSize',9,'Clipping','off');
    text(a,showMax+1.3,z,sprintf('%.3f',row.R2),'FontName','Times New Roman', ...
        'FontSize',9,'Clipping','off');
end
text(a,showMax+1.3,numel(names)+.56,'R^{2}','FontName','Times New Roman','FontSize',9.2,'Clipping','off');
set(a,'XLim',[0 showMax],'YLim',[.45 numel(names)+.77],'YTick',[],'XTick',0:5:showMax);
xlabel(a,'RMSE / PM_{2.5} 原表尺度','FontName',font,'FontSize',9.5);
title(a,'(a)  整体验证误差与决定系数','FontName',font,'FontSize',10,'FontWeight','normal');

b=axes(f,'Position',[.705 .17 .264 .66],'FontName','Times New Roman','FontSize',9,'Box','off', ...
    'TickDir','out','LineWidth',.62,'TickLength',[.012 .012]);
hold(b,'on');
xline(b,0,'--','Color',[.40 .42 .44],'LineWidth',.72);
compare=["baseline","weather_history","gas_history","pollution_memory"];
key=gobjects(numel(compare),1);
symbols={'x','o','s','d'};
offsets=linspace(.22,-.22,numel(compare));
biases=[];
for k=1:4
    for j=1:numel(compare)
        row=data(data.scope=="情景"+string(k) & data.model==compare(j),:);
        c=palette(names==compare(j),:);
        key(j)=plot(b,row.bias,5-k+offsets(j),symbols{j},'Color',c, ...
            'MarkerFaceColor','w','MarkerSize',5.6,'LineWidth',1.1);
        biases(end+1)=row.bias; %#ok<AGROW>
    end
end
groups=["较好 / 偏高","较好 / 偏低","较差 / 偏高","较差 / 偏低"];
lo=5*floor((min(biases)-1)/5); hi=5*ceil((max(biases)+1)/5);
for k=1:4
    text(b,lo-.65,5-k,groups(k),'FontName',font,'FontSize',8.9, ...
        'HorizontalAlignment','right','Clipping','off');
end
set(b,'XLim',[lo hi],'XTick',lo:5:hi,'YLim',[.45 4.55],'YTick',[]);
xlabel(b,'平均偏差（预测值减实测值）','FontName',font,'FontSize',9.5);
title(b,'(b)  扩散条件与 PM_{2.5} 情景的偏差','FontName',font,'FontSize',10,'FontWeight','normal');
legendLabels=["原图模型","前期气象","前期气象 + 三种气体","前期污染背景"];
L=legend(b,key,legendLabels,'Orientation','horizontal','Box','off','FontName',font, ...
    'FontSize',8.2,'Units','normalized');
pos=L.Position;
L.Position=[.68-pos(3)/2 .928 pos(3) pos(4)];
path=fullfile(folder,'长沙XGBoost_优化前后同样本对比');
exportgraphics(f,[path '.png'],'Resolution',600);
exportgraphics(f,[path '.pdf'],'ContentType','vector');
savefig(f,[path '.fig']);
close(f);
end
