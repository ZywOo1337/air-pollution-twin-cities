function plot_changsha_joint_weather_shap(gridFile,outputFolder)
% Draw support and paired attribution difference in identical humidity/radiation bins.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1
    gridFile=fullfile(root,'outputs','changsha_four_states_threshold_20261130','followup','joint','grid.csv');
end
if nargin<2
    outputFolder=fileparts(gridFile);
end
t=readtable(gridFile,'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
required={'state','rh_index','radiation_index','RH_center','SSR_center','n','dates','mean_diff','supported','direction'};
assert(all(ismember(required,t.Properties.VariableNames)), 'Unexpected joint-bin table columns.');
t=t(ismember(t.state,1:4),:);
rh=sort(unique(t.rh_index));
ssr=sort(unique(t.radiation_index));
assert(isequal(unique(t.state),(1:4)') && numel(rh)>1 && numel(ssr)>1);
assert(height(t)==4*numel(rh)*numel(ssr) && height(unique(t(:,required(1:3))))==height(t));
assert(all(t.n>=t.dates & t.dates>=0) && all((t.n>0)==(t.dates>0)));
if isnumeric(t.supported) || islogical(t.supported)
    assert(all(ismember(t.supported,[0 1])));
    t.supported=logical(t.supported);
else
    status=lower(string(t.supported));
    assert(all(ismember(status,["false" "true" "0" "1"])));
    t.supported=ismember(status,["true" "1"]);
end
assert(all(isfinite(t.mean_diff(t.supported))) && all(t.n(t.supported)>0));
assert(all(ismember(t.direction,[-1 0 1])) && all(t.direction(~t.supported)==0));

rhEdges=equalWidthEdges(t.rh_index,t.RH_center,rh);
ssrEdges=equalWidthEdges(t.radiation_index,t.SSR_center,ssr);
[~,xIndex]=ismember(t.rh_index,rh);
[~,yIndex]=ismember(t.radiation_index,ssr);
t.xLow=rhEdges(xIndex);
t.xHigh=rhEdges(xIndex+1);
t.yLow=ssrEdges(yIndex);
t.yHigh=ssrEdges(yIndex+1);

shape=[18.8 16.1];
locations=[.115 .548 .343 .349;.527 .548 .343 .349; ...
           .115 .130 .343 .349;.527 .130 .343 .349];
names=["扩散较好，PM_{2.5} 偏高","扩散较好，PM_{2.5} 偏低", ...
       "扩散较差，PM_{2.5} 偏高","扩散较差，PM_{2.5} 偏低"];
chinese='宋体';
ink=[.13 .16 .18];
countMap=interp1([0 .45 1],[.85 .94 .96;.29 .59 .67;.02 .22 .39],linspace(0,1,256));
diffMap=interp1([0 .50 1],[.68 .24 .12;.97 .97 .97;.04 .32 .56],linspace(0,1,256));
maxDates=max(t.dates);
countLimits=[0 log10(max(2,maxDates))];
largest=max(abs(t.mean_diff(t.supported)),[],'omitnan');
if isempty(largest) || largest==0
    largest=1;
end
largest=ceil(largest*2)/2;
assert(isfinite(largest) && largest>0);
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

for difference=[false true]
    f=figure('Color','w','Visible','off','Units','centimeters','Position',[2 2 shape], ...
        'PaperUnits','centimeters','PaperSize',shape,'PaperPosition',[0 0 shape],'PaperPositionMode','manual');
    cleanup=onCleanup(@() close(f));
    if difference
        colorMap=diffMap;
        limits=[-largest largest];
        mainCaption='颜色表示两项平均绝对 SHAP 的差，蓝色为湿度贡献较大，橙色为辐射贡献较大。';
        keyCaption='灰色为样本支持不足，白色为无观测。黑点表示两种重抽样核验均支持该贡献差的方向。';
        stem='长沙四情景_湿度辐射联合SHAP贡献差';
    else
        colorMap=countMap;
        limits=countLimits;
        mainCaption='颜色深浅表示每格观测日期数，格内数字为站点日记录数。';
        keyCaption='色标按对数间距显示原始日期数，空白网格没有观测。';
        stem='长沙四情景_湿度辐射联合观测支持';
    end
    for state=1:4
        a=axes(f,'Position',locations(state,:),'FontName','Times New Roman','FontSize',8.7, ...
            'TickDir','out','TickLength',[.012 .012],'XColor',ink,'YColor',ink,'LineWidth',.65,'Layer','top');
        hold(a,'on');
        colormap(a,colorMap);
        clim(a,limits);
        panel=t(t.state==state,:);
        cells(a,panel,[1 1 1]);
        if difference
            cells(a,panel(panel.n>0 & ~panel.supported,:),[.85 .87 .88]);
            show=panel(panel.supported,:);
            cells(a,show,show.mean_diff);
            marked=show.direction~=0;
            plot(a,show.RH_center(marked),show.SSR_center(marked),'k.','MarkerSize',9);
        else
            show=panel(panel.n>0,:);
            value=log10(show.dates);
            cells(a,show,value);
            for row=1:height(show)
                q=max(1,min(256,1+floor(255*value(row)/limits(2))));
                light=colorMap(q,:)*[.213;.715;.072];
                labelColor=ink;
                if light<.47
                    labelColor=[1 1 1];
                end
                text(a,show.RH_center(row),show.SSR_center(row),string(show.n(row)), ...
                    'HorizontalAlignment','center','VerticalAlignment','middle','FontName','Times New Roman', ...
                    'FontSize',6.1,'Color',labelColor,'Clipping','on');
            end
        end
        set(a,'XLim',[rhEdges(1) rhEdges(end)],'YLim',[ssrEdges(1) ssrEdges(end)], ...
            'XTick',0:.2:1,'YTick',0:.2:1,'Box','on');
        xtickformat(a,'%.1f');
        ytickformat(a,'%.1f');
        if state<=2
            set(a,'XTickLabel',[]);
        else
            xlabel(a,'相对湿度标准化值','FontName',chinese,'FontSize',9.4);
        end
        if mod(state,2)==0
            set(a,'YTickLabel',[]);
        else
            ylabel(a,'太阳辐射标准化值','FontName',chinese,'FontSize',9.4);
        end
        title(a,sprintf('(%c) %s  (n = %s)','a'+state-1,names(state),withSeparators(sum(panel.n))), ...
            'FontName',chinese,'FontSize',9.6,'FontWeight','normal');
    end
    bar=colorbar(a);
    bar.Position=[.897 .246 .013 .542];
    a.Position=locations(4,:);
    set(bar,'Color',ink,'FontName','Times New Roman','FontSize',8.2,'TickDirection','out','LineWidth',.55);
    if difference
        bar.Ticks=linspace(limits(1),limits(2),5);
        bar.Label.String='|SHAP_{湿度}| 减 |SHAP_{辐射}|';
    else
        tick=sort([10.^(0:floor(log10(maxDates))) 3.*10.^(0:floor(log10(maxDates)))]);
        tick=tick(tick<=maxDates);
        if maxDates/tick(end)>=1.55
            tick(end+1)=maxDates;
        end
        bar.Ticks=log10(tick);
        bar.TickLabels=string(tick);
        bar.Label.String='观测日期数 / 天';
    end
    bar.Label.FontName=chinese;
    bar.Label.FontSize=8.7;
    annotation(f,'textbox',[.105 .025 .804 .043],'String',{mainCaption,keyCaption}, ...
        'EdgeColor','none','Margin',0,'FontName',chinese,'FontSize',8.15, ...
        'HorizontalAlignment','center','VerticalAlignment','middle','Color',ink);
    path=string(fullfile(outputFolder,stem));
    print(f,path+'.png','-dpng','-r600');
    exportgraphics(f,path+'.pdf','ContentType','vector');
    savefig(f,path+'.fig');
    clear cleanup;
end
end


function edges=equalWidthEdges(index,center,values)
centers=arrayfun(@(i) mean(center(index==i)),values);
gaps=diff(centers);
assert(all(gaps>0) && max(abs(gaps-gaps(1)))<1e-8);
assert(all(abs(center-(centers(1)+(index-values(1))*gaps(1)))<1e-8));
edges=[centers-gaps(1)/2; centers(end)+gaps(1)/2];
assert(abs(edges(1))<1e-8 && abs(edges(end)-1)<1e-8);
edges([1 end])=[0 1];
end


function cells(ax,grid,color)
if isempty(grid)
    return
end
xs=[grid.xLow,grid.xHigh,grid.xHigh,grid.xLow]';
ys=[grid.yLow,grid.yLow,grid.yHigh,grid.yHigh]';
faces=reshape(1:numel(xs),4,[])';
outline=[.82 .85 .87];
if numel(color)==3 && isrow(color)
    patch(ax,'Faces',faces,'Vertices',[xs(:),ys(:)],'FaceColor',color, ...
        'EdgeColor',outline,'LineWidth',.45);
else
    patch(ax,'Faces',faces,'Vertices',[xs(:),ys(:)],'FaceVertexCData',color(:),'FaceColor','flat', ...
        'EdgeColor',outline,'LineWidth',.45,'CDataMapping','scaled');
end
end


function text=withSeparators(value)
text=regexprep(sprintf('%d',value),'\B(?=(\d{3})+(?!\d))',',');
end
