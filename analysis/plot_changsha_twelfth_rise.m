function plot_changsha_twelfth_rise(predictions, model, modelLabel, outputPath)
% Compare paired severe-rise station errors and prior missed citywide outbreaks.
arguments
    predictions (1,1) string
    model (1,1) string
    modelLabel (1,1) string
    outputPath (1,1) string
end

root=fileparts(fileparts(mfilename('fullpath')));
data=readtable(predictions,'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
raw=readtable(fullfile(root,'outputs','changsha_four_states_20261120','全部站点日四情景.csv'), ...
    'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
assert(height(data)==7304 && height(unique(data(:,{'Site','Date'})))==7304);
assert(numel(unique(data.Site))==10 && numel(unique(data.Date))==731);
if ~isdatetime(data.Date)
    data.Date=datetime(data.Date,'InputFormat','yyyy-MM-dd');
end
if ~isdatetime(raw.Date)
    raw.Date=datetime(raw.Date,'InputFormat','yyyy-MM-dd');
end
[found,idx]=ismember(data.source_excel_row,raw.source_excel_row);
assert(all(found) && isequal(data.CPM,raw.CPM(idx)) && ...
    isequal(data.Site,raw.Site(idx)) && isequal(data.Date,raw.Date(idx)));
original=data.city_jump_risk_hourly;
reference=readtable(fullfile(root,'outputs','changsha_xgb_optimization_fixed_holdout', ...
    'tenth_round_risk_hourly','predictions.csv'),'Encoding','UTF-8','TextType','string');
[found,idx]=ismember(data.source_excel_row,reference.source_excel_row);
assert(all(found) && isequal(original,reference.city_jump_risk_hourly(idx)));
estimated=data.(model);
assert(isnumeric(estimated) && all(isfinite([original;estimated])));

rawKey=string(raw.Site)+"|"+string(raw.Date,'yyyy-MM-dd');
priorKey=string(data.Site)+"|"+string(data.Date-days(1),'yyyy-MM-dd');
[hasPrior,idx]=ismember(priorKey,rawKey);
prior=nan(height(data),1);
prior(hasPrior)=raw.CPM(idx(hasPrior));
limit=quantile(raw.CPM(raw.Date<min(data.Date)),.90);
assert(limit==87);
rise=hasPrior & data.CPM>=limit & (data.CPM-prior)>70;
dates=unique(data.Date(rise));
assert(numel(dates)==8 && nnz(rise)==52);
errors=[original-data.CPM,estimated-data.CPM];
severe=zeros(numel(dates),2);
for j=1:numel(dates)
    severe(j,:)=mean(abs(errors(rise & data.Date==dates(j),:)),1);
end
miss=datetime(["2024-01-07","2024-10-28","2024-11-01"],'InputFormat','yyyy-MM-dd');
missed=zeros(numel(miss),2);
for j=1:numel(miss)
    selected=data.Date==miss(j);
    assert(nnz(selected)==10);
    missed(j,:)=mean(errors(selected,:),1);
end
fprintf('Severe rise dates: N=%d, station-days=%d, paired date MAE %.6f -> %.6f\n', ...
    numel(dates),nnz(rise),mean(severe(:,1)),mean(severe(:,2)));
for j=1:numel(miss)
    fprintf('Prior miss %s: mean bias %.6f -> %.6f\n',string(miss(j),'yyyy-MM-dd'),missed(j,:));
end

shape=[18.9 7.45];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 shape], ...
    'PaperUnits','centimeters','PaperSize',shape,'PaperPositionMode','manual','PaperPosition',[0 0 shape]);
cleanup=onCleanup(@() close(f));
font='宋体';
ink=[.15 .18 .19];
grey=[.45 .49 .51];
colors=[.35 .39 .42;.10 .37 .57];
a=axes(f,'Position',[.133 .217 .347 .57]);
b=axes(f,'Position',[.650 .217 .312 .57]);
allDates={dates,miss};
allMetrics={severe,missed};
titles=["(a) 高浓度骤升日的站点 MAE","(b) 第十轮漏触发日的全市平均偏差"];
xlabels=["日期内站点 MAE（原表尺度）","平均偏差（估计值减实测值，原表尺度）"];
for k=1:2
    ax=[a b];
    ax=ax(k);
    dates=allDates{k};
    values=allMetrics{k};
    count=numel(dates);
    ys=count:-1:1;
    set(ax,'FontName','Times New Roman','FontSize',9,'Color','w','XColor',ink,'YColor',ink, ...
        'LineWidth',.65,'Box','off','TickDir','out','TickLength',[.011 .011],'Layer','top');
    hold(ax,'on');
    if k==2
        xline(ax,0,'--','Color',grey,'LineWidth',.8);
    end
    for j=1:count
        offset=0;
        if abs(values(j,1)-values(j,2))<2.0
            offset=.085;
        end
        y=ys(j)+[-offset offset];
        plot(ax,values(j,:),y,'-','Color',[.70 .72 .74],'LineWidth',.85);
        plot(ax,values(j,1),y(1),'o','Color',colors(1,:),'MarkerFaceColor','w', ...
            'MarkerSize',5.1,'LineWidth',.95);
        plot(ax,values(j,2),y(2),'d','Color',colors(2,:),'MarkerFaceColor',colors(2,:), ...
            'MarkerSize',4.6,'LineWidth',.75);
    end
    lo=min(0,min(values,[],'all'));
    hi=max(0,max(values,[],'all'));
    limits=[lo hi]+[-.045 .07]*max(1,hi-lo);
    if k==1
        limits(1)=0;
    end
    set(ax,'XLim',limits,'YLim',[.45 count+.55],'YTick',1:count, ...
        'YTickLabel',cellstr(string(flip(dates),'yyyy-MM-dd')));
    xlabel(ax,xlabels(k),'FontName',font,'FontSize',9);
    title(ax,titles(k),'FontName',font,'FontSize',10.4,'FontWeight','normal');
end
legendA=plot(a,nan,nan,'o','Color',colors(1,:),'MarkerFaceColor','w','MarkerSize',5.1,'LineWidth',.95);
legendB=plot(a,nan,nan,'d','Color',colors(2,:),'MarkerFaceColor',colors(2,:),'MarkerSize',4.6);
L=legend(a,[legendA legendB],{'第十轮小时气象风险修正',char(modelLabel)}, ...
    'Orientation','horizontal','FontName',font,'FontSize',8.75,'Box','off','Units','normalized');
pos=L.Position;
L.Position=[.50-pos(3)/2 .889 pos(3) pos(4)];
annotation(f,'textbox',[.068 .041 .86 .062], ...
    'String','高浓度骤升按站点筛选，实测值达到训练期第 90 百分位且较前一日升高超过 70。漏触发日偏差使用当日全部站点。', ...
    'FitBoxToText','off','EdgeColor','none','FontName',font,'FontSize',7.7, ...
    'HorizontalAlignment','center','VerticalAlignment','middle','Color',grey);

folder=fileparts(outputPath);
if strlength(folder)>0 && ~isfolder(folder)
    mkdir(folder);
end
print(f,outputPath+".png",'-dpng','-r600');
exportgraphics(f,outputPath+".pdf",'ContentType','vector');
savefig(f,outputPath+".fig");
end
