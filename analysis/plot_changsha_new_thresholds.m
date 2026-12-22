function plot_changsha_new_thresholds(section)
% Vector figures for the Changsha scenario threshold analysis.
root = fileparts(fileparts(mfilename('fullpath')));
data = fullfile(root,'outputs','changsha_new_thresholds_20261120');
output = fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景','其他因子阈值筛查');
if ~isfolder(output), mkdir(output); end
font = '宋体';
ochre = [.72 .25 .09];
navy = [.02 .31 .54];
headings = ["扩散较好，PM_{2.5}偏高","扩散较好，PM_{2.5}偏低", ...
            "扩散较差，PM_{2.5}偏高","扩散较差，PM_{2.5}偏低"];
if nargin>0 && strcmp(section,'humidity')
    plotHumidity(root,output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'commonBins')
    plotCommonBins(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'ownAxes')
    plotOwnAxes(data,output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'pairedAxes')
    plotPairedAxes(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'sameSamples')
    plotSameSamples(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'minmax')
    plotMinMax(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'minmaxSmooth')
    plotMinMaxSmooth(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'minmaxPaper')
    plotMinMaxPaper(output,font,ochre,navy,headings);
    return
end
if nargin>0 && strcmp(section,'minmaxBinned')
    plotMinMaxBinned(output,font,ochre,navy,headings,false);
    return
end
if nargin>0 && strcmp(section,'minmaxBinnedRevised')
    plotMinMaxBinned(output,font,ochre,navy,headings,true);
    return
end
source = @(name) readtable(fullfile(data,name),'Encoding','UTF-8','TextType','string');
pair = source('pairs/gas_curves.csv');
tail = source('pairs/CO_O3_tail.csv');
met = source('self/self_curves.csv');
metRoots = source('self/self_candidates.csv');
gas = source('self/self_gas_curves.csv');
gasRoots = source('self/self_gas_candidates.csv');
periods = ["test" "discovery"];
colors = [ochre; navy];
symbols = {'s','o'};
species = ["CO","O₃"];
f = newFigure();
both = pair.mean_abs(ismember(pair.factor,species));
upper = ceil(max(both,[],'omitmissing')/4)*4;
for k=1:4
    ax = panelAxes(f,k,font);
    % Earlier series behind the verification series.
    for p=2:-1:1
        for j=1:2
            v=pair(pair.state==k & pair.factor==species(j) & pair.period==periods(p),:);
            if p==2
                lg(j+2)=plot(ax,v.x,v.mean_abs,'--','Color',colors(j,:)*.72+.28,'LineWidth',.9); %#ok<AGROW>
            else
                lg(j)=plot(ax,v.x,v.mean_abs,'-','Color',colors(j,:),'LineWidth',1.25, ...
                    'Marker',symbols{j},'MarkerSize',3.5,'MarkerFaceColor',colors(j,:)); %#ok<AGROW>
            end
        end
    end
    crossing=tail.first_two(tail.state==k & tail.period=="验证期" & tail.bins==10);
    lg(5)=plot(ax,nan,nan,'kd','MarkerFaceColor','w','MarkerSize',4.8,'LineWidth',.9);
    if isfinite(crossing)
        v=pair(pair.state==k & pair.factor=="O₃" & pair.period=="test" & isfinite(pair.mean_abs),:);
        h=interp1(v.x,v.mean_abs,crossing);
        plot(ax,[crossing crossing],[0 h],':','Color',[.23 .23 .23],'LineWidth',.8);
        plot(ax,crossing,h,'kd','MarkerFaceColor','w','MarkerSize',4.8,'LineWidth',.9);
        text(ax,crossing+3,.76,sprintf('%.0f',crossing),'FontName','Times New Roman','FontSize',8);
    end
    xlim(ax,[10 205]); xticks(ax,25:25:200);
    ylim(ax,[0 upper]); yticks(ax,0:4:upper);
    if k<=2, ax.XTickLabel=[]; end
    if mod(k,2)==1
        ylabel(ax,'平均 |SHAP| / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    panelTitle(ax,k,headings(k),font);
end
makeLegend(ax,lg,{'CO，验证期','O_3，验证期','CO，筛选期','O_3，筛选期','验证期交点'},font);
commonLabel(f,[.155 .001 .79 .055],'同日 O_3 浓度 / 原表尺度',font,0);
exportFigure(f,output,'图1_CO与O3贡献沿臭氧浓度的变化');

f = newFigure();
vars = ["CO","气温","边界层高度","相对湿度"];
groups = [3 2 3 2];
xlabels = ["CO 浓度 / 原表尺度","气温 / °C","边界层高度 / m","相对湿度 / %"];
for k=1:4
    ax=panelAxes(f,k,font);
    pos=ax.Position;
    pos(2)=.123+.464*(k<=2);
    pos(4)=.274;
    ax.Position=pos;
    c=met; r=metRoots;
    if k==1, c=gas; r=gasRoots; end
    g=groups(k);
    curve=c(c.state==g & c.feature==vars(k),:);
    cand=r(r.state==g & r.feature==vars(k) & r.hits>=80 & isfinite(r.x),:);
    valid=find(isfinite(curve.y)&isfinite(curve.lo)&isfinite(curve.hi));
    runs=splitRuns(valid);
    for j=1:numel(runs)
        ii=runs{j}; xx=curve.x(ii);
        fill(ax,[xx;flipud(xx)],[curve.lo(ii);flipud(curve.hi(ii))],[.84 .90 .95], ...
            'EdgeColor','none','HandleVisibility','off');
    end
    plot(ax,curve.discovery_x,curve.discovery_y,'--','Color',[.37 .39 .41],'LineWidth',.95);
    plot(ax,curve.x,curve.y,'-o','Color',navy,'MarkerFaceColor',navy,'MarkerSize',3.4,'LineWidth',1.2);
    yline(ax,0,':','Color',[.24 .24 .24],'LineWidth',.8);
    for j=1:height(cand)
        plot(ax,[cand.lo(j) cand.hi(j)],[0 0],'-','Color',ochre,'LineWidth',1.8);
        plot(ax,cand.x(j),0,'d','Color',ochre,'MarkerFaceColor','w','LineWidth',1,'MarkerSize',4.8);
    end
    if k==1, xlim(ax,[520 1660]); xticks(ax,600:200:1600); end
    if k==2, xlim(ax,[0 35]); xticks(ax,0:5:35); end
    if k==3, xlim(ax,[140 600]); xticks(ax,150:100:550); end
    if k==4, xlim(ax,[30 100]); xticks(ax,30:10:100); end
    xlabel(ax,xlabels(k),'FontName',font,'FontSize',9);
    if mod(k,2)==1
        ylabel(ax,'平均 SHAP / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    panelTitle(ax,k,headings(g),font);
end
ll(1)=plot(ax,nan,nan,'-o','Color',navy,'MarkerFaceColor',navy,'MarkerSize',3.4,'LineWidth',1.2);
ll(2)=plot(ax,nan,nan,'--','Color',[.37 .39 .41],'LineWidth',.95);
ll(3)=patch(ax,nan,nan,[.84 .90 .95],'EdgeColor','none');
ll(4)=plot(ax,nan,nan,'-d','Color',ochre,'MarkerFaceColor','w','LineWidth',1,'MarkerSize',4.8);
makeLegend(ax,ll,{'验证期','筛选期','验证期逐点 95% 区间','过零位置及条件区间'},font);
exportFigure(f,output,'图2_代表性因子SHAP过零位置');
plotHumidity(root,output,font,ochre,navy,headings);
end

function plotHumidity(root,output,font,ochre,navy,headings)
file=fullfile(root,'outputs','changsha_four_states_20261120','两条曲线与样本支持.csv');
data=readtable(file,'Encoding','UTF-8','TextType','string');
f=newFigure();
values=[data.absRH(data.ok==1);data.absSSR(data.ok==1)];
upper=ceil(max(values));
for k=1:4
    ax=panelAxes(f,k,font);
    v=data(data.state==k & data.axis=="CO3",:);
    v.absRH(v.ok==0)=NaN;
    v.absSSR(v.ok==0)=NaN;
    lg(1)=plot(ax,v.x,v.absRH,'-o','Color',navy,'MarkerFaceColor',navy, ...
        'MarkerSize',3.5,'LineWidth',1.25); %#ok<AGROW>
    lg(2)=plot(ax,v.x,v.absSSR,'--s','Color',ochre,'MarkerFaceColor','w', ...
        'MarkerSize',3.7,'LineWidth',1.25); %#ok<AGROW>
    xlim(ax,[10 205]); xticks(ax,25:25:200);
    ylim(ax,[0 upper+.25]); yticks(ax,0:upper);
    if k<=2, ax.XTickLabel=[]; end
    if mod(k,2)==1
        ylabel(ax,'平均 |SHAP| / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    panelTitle(ax,k,headings(k),font);
end
makeLegend(ax,lg,{'相对湿度','太阳辐射'},font);
commonLabel(f,[.155 .001 .79 .055],'同日 O_3 浓度 / 原表尺度',font,0);
exportFigure(f,output,'图3_相对湿度与太阳辐射贡献沿臭氧浓度的变化');
end

function plotCommonBins(output,font,ochre,navy,headings)
file=fullfile(output,'核验数据','统一O3区间作图数据.csv');
d=readtable(file,'Encoding','UTF-8');
shown=d.show==1;
extent=d(shown,:);
xlimits=[10 max(extent.ozone_right)];
m=ceil(max([extent.CO;extent.O3])/3)*3;
diffLimits=[floor(min([extent.lower;extent.difference],[],'omitmissing')/4)*4, ...
            ceil(max([extent.upper;extent.difference],[],'omitmissing')/4)*4];
bandColor=[.90 .94 .97];
for kind=1:2
    f=newFigure();
    for k=1:4
        ax=panelAxes(f,k,font);
        v=d(d.state==k,:);
        show=v.show==1;
        if kind==1
            yr=[0 m];
        else
            yr=diffLimits;
        end
        shade=patch(ax,[154 178 178 154],[yr(1) yr(1) yr(2) yr(2)],bandColor,'EdgeColor','none');
        if kind==1
            v.CO(~show)=NaN;
            v.O3(~show)=NaN;
            pCO=plot(ax,v.x,v.CO,'-s','Color',ochre,'MarkerFaceColor',ochre, ...
                'MarkerSize',3.9,'LineWidth',1.25);
            pO3=plot(ax,v.x,v.O3,'--o','Color',navy,'MarkerFaceColor','w', ...
                'MarkerSize',4.2,'LineWidth',1.25);
            yticks(ax,0:3:m);
            ytext='平均 |SHAP| / PM_{2.5} 原表尺度';
        else
            yline(ax,0,':','Color',[.28 .28 .28],'LineWidth',.9);
            ci=find(show & isfinite(v.lower) & isfinite(v.upper));
            for j=ci'
                xx=v.x(j);
                low=v.lower(j); high=v.upper(j);
                pCI=plot(ax,[xx-1.8 xx+1.8 NaN xx xx NaN xx-1.8 xx+1.8], ...
                    [low low NaN low high NaN high high],'-','Color',navy,'LineWidth',.95);
            end
            pDiff=plot(ax,v.x(show),v.difference(show),'o','Color',navy,'MarkerFaceColor','w', ...
                'MarkerSize',4.3,'LineWidth',1.05);
            yticks(ax,yr(1):4:yr(2));
            ytext='平均 |SHAP| 差值 / PM_{2.5} 原表尺度';
        end
        xlim(ax,xlimits); ylim(ax,yr);
        xticks(ax,10:24:xlimits(2));
        if k<=2, ax.XTickLabel=[]; end
        if mod(k,2)==1, ylabel(ax,ytext,'FontName',font,'FontSize',8.4); end
        panelTitle(ax,k,headings(k),font);
    end
    if kind==1
        makeLegend(ax,[pCO pO3 shade],{'CO','O_3','共同高 O_3 区间'},font);
        name='图4_统一O3区间的CO和O3贡献';
    else
        makeLegend(ax,[pDiff pCI shade],{'O_3 减 CO','逐档 95% 重抽样区间','共同高 O_3 区间'},font);
        name='图5_统一O3区间的CO和O3贡献差值';
    end
    commonLabel(f,[.155 .001 .79 .055],'同日 O_3 浓度 / 原表尺度',font,0);
    exportFigure(f,output,name);
end
end

function f = newFigure()
f = figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 17.7 13.3]);
end

function plotMinMaxBinned(output,font,ochre,navy,headings,mergeSparse)
file=fullfile(output,'核验数据','极差标准化20组双曲线.csv');
d=readtable(file,'Encoding','UTF-8');
states=readtable(fullfile(fileparts(output),'四情景分布及实测值汇总.csv'),'Encoding','UTF-8');
assert(height(d)==80 && isequal(states.state,(1:4)'));
filename='图11_极差标准化的20档贡献折线';
binWidth=repmat(.05,4,1);
if mergeSparse
    coarse=readtable(fullfile(output,'核验数据','极差标准化双曲线.csv'),'Encoding','UTF-8');
    d=[coarse(coarse.state==1,:);d(d.state~=1,:)];
    binWidth(1)=.10;
    filename='图11_极差标准化贡献折线_左上分档修订';
end
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 17.8 12]);
colors=[navy;ochre];
yTop=4*ceil(max([d.RH;d.SSR;d.rh_hi;d.ssr_hi],[],'omitmissing')/4);
for k=1:4
    left=.117+.447*mod(k-1,2);
    bottom=.134+.412*(k<=2);
    ax=axes(f,'Position',[left bottom .390 .304],'FontName','Times New Roman', ...
        'FontSize',8.8,'LineWidth',.63,'Box','off','TickDir','out','TickLength',[.012 .012], ...
        'XColor',[.2 .2 .2],'YColor',[.2 .2 .2]);
    hold(ax,'on');
    v=d(d.state==k,:);
    means=[v.RH v.SSR];
    low=[v.rh_lo v.ssr_lo]; high=[v.rh_hi v.ssr_hi];
    for j=1:2
        ci=isfinite(means(:,j))&isfinite(low(:,j))&isfinite(high(:,j));
        x=v.z(ci);
        a=low(ci,j); b=high(ci,j);
        xwhiskers=[x,x,nan(size(x))]';
        ywhiskers=[a,b,nan(size(x))]';
        plot(ax,xwhiskers(:),ywhiskers(:),'-','Color',.60+.40*colors(j,:),'LineWidth',.55);
    end
    rh=plot(ax,v.z,v.RH,'-o','Color',navy,'MarkerFaceColor','w','MarkerSize',3.55,'LineWidth',1.05);
    solar=plot(ax,v.z,v.SSR,'--s','Color',ochre,'MarkerFaceColor','w','MarkerSize',3.35,'LineWidth',1.05);
    xlim(ax,[0 1]); xticks(ax,0:.2:1); xtickformat(ax,'%.1f');
    ylim(ax,[0 yTop+.3]); yticks(ax,0:4:yTop);
    set(ax,'YGrid','on','GridColor',[.78 .80 .81],'GridAlpha',.25);
    if k<=2, ax.XTickLabel=[]; end
    if mod(k,2)==1
        ylabel(ax,'平均 |SHAP|','FontName',font,'FontSize',9.2);
    end
    panelTitle(ax,k,headings(k),font);
    detail=sprintf('n = %d',states.test_n(k));
    if mergeSparse
        detail=sprintf('%s   档宽 %.2f',detail,binWidth(k));
    end
    text(ax,.972,.91,detail,'Units','normalized', ...
        'HorizontalAlignment','right','FontName',font,'FontSize',8.4, ...
        'Color',[.36 .36 .36]);
end
ciKey=plot(ax,nan,nan,'|','Color',[.50 .53 .56],'MarkerSize',8,'LineWidth',.75);
makeLegend(ax,[rh solar ciKey],{'相对湿度','太阳辐射','95% 重抽样区间'},font);
commonLabel(f,[.135 .014 .815 .057],'极差标准化值 z（无量纲）',font,0);
exportFigure(f,output,filename);
end

function plotMinMaxPaper(output,font,ochre,navy,headings)
read=@(name) readtable(fullfile(output,'核验数据',name),'Encoding','UTF-8');
curves=read('极差标准化局部平均曲线.csv');
points=read('极差标准化逐站日散点.csv');
f=figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 18.4 14.7]);
colors=[navy;ochre];
edges=[min([0;points.rh_z;points.ssr_z])-.004, 0:.025:1, 1.006];
fractions=zeros(4,2,numel(edges)-1);
sizes=zeros(4,1);
for k=1:4
    samples=points(points.state==k,:);
    sizes(k)=height(samples);
    fractions(k,1,:)=histcounts(samples.rh_z,edges)/sizes(k);
    fractions(k,2,:)=histcounts(samples.ssr_z,edges)/sizes(k);
end
assert(all(abs(sum(fractions,3)-1)<1e-12,'all'));
extent=max(fractions(:));
yMax=4*ceil(max([curves.RH;curves.SSR;curves.rh_hi;curves.ssr_hi],[],'omitmissing')/4)+.35;
for k=1:4
    left=.117+.448*mod(k-1,2);
    bottom=.156+.427*(k<=2);
    width=.385;
    ax=axes(f,'Position',[left bottom width .253], ...
        'FontName','Times New Roman','FontSize',9,'TickDir','out', ...
        'TickLength',[.010 .010],'LineWidth',.65,'Box','off','Layer','top', ...
        'YGrid','on','GridColor',[.76 .78 .80],'GridAlpha',.28);
    hold(ax,'on');
    v=curves(curves.state==k,:);
    means=[v.RH v.SSR];
    lower=[v.rh_lo v.ssr_lo]; upper=[v.rh_hi v.ssr_hi];
    for j=1:2
        indices=find(isfinite(lower(:,j)) & isfinite(upper(:,j)));
        if isempty(indices), continue; end
        groups=splitRuns(indices);
        for g=1:numel(groups)
            ix=groups{g};
            patch(ax,[v.z(ix);flipud(v.z(ix))],[lower(ix,j);flipud(upper(ix,j))], ...
                .86+.14*colors(j,:),'EdgeColor','none');
        end
    end
    rh=plot(ax,v.z,means(:,1),'-','Color',navy,'LineWidth',1.5);
    ssr=plot(ax,v.z,means(:,2),'--','Color',ochre,'LineWidth',1.45);
    xlim(ax,[edges(1) edges(end)]); xticks(ax,0:.2:1); ax.XTickLabel=[];
    ylim(ax,[0 yMax]); yticks(ax,0:4:yMax);
    if mod(k,2)==1
        ylabel(ax,'局部平均 |SHAP|','FontName',font,'FontSize',9.3);
    end
    panelTitle(ax,k,headings(k),font);
    text(ax,.974,.91,sprintf('n = %d',sizes(k)),'Units','normalized', ...
        'HorizontalAlignment','right','FontName','Times New Roman','FontSize',8.6, ...
        'Color',[.28 .28 .28]);

    strip=axes(f,'Position',[left bottom-.061 width .043], ...
        'FontName','Times New Roman','FontSize',8.8,'TickDir','out', ...
        'TickLength',[.008 .008],'LineWidth',.55,'Box','off','Layer','top');
    hold(strip,'on');
    for j=1:2
        row=2-j;
        for b=1:numel(edges)-1
            alpha=.86*sqrt(fractions(k,j,b)/extent);
            face=(1-alpha)*[.978 .982 .985]+alpha*colors(j,:);
            patch(strip,edges(b+[0 1 1 0]),row+[.09 .09 .91 .91],face,'EdgeColor','none');
        end
    end
    xlim(strip,[edges(1) edges(end)]); ylim(strip,[0 2]);
    xticks(strip,0:.2:1); xtickformat(strip,'%.1f');
    if mod(k,2)==1
        set(strip,'YTick',[.5 1.5],'YTickLabel',{'辐射','湿度'},'FontName',font,'FontSize',7.8);
    else
        yticks(strip,[]);
    end
end
ci=patch(ax,nan,nan,[.84 .86 .88],'EdgeColor','none');
makeLegend(ax,[rh ssr ci],{'相对湿度','太阳辐射','逐点 95% 重抽样区间'},font);
commonLabel(f,[.14 .004 .81 .056],'极差标准化值 z（无量纲）',font,0);
exportFigure(f,output,'图10_标准化气象因子贡献_论文版');
end

function plotMinMaxSmooth(output,font,ochre,navy,headings)
read=@(name) readtable(fullfile(output,'核验数据',name),'Encoding','UTF-8');
curves=read('极差标准化局部平均曲线.csv');
points=read('极差标准化逐站日散点.csv');
crossings=read('极差标准化局部平均交点.csv');
f=newFigure();
xMin=min([0;points.rh_z;points.ssr_z])-.012;
yMax=5*ceil(max([points.rh_shap;points.ssr_shap])/5)+.25;
for k=1:4
    ax=panelAxes(f,k,'Times New Roman');
    pts=points(points.state==k,:);
    lineData=curves(curves.state==k,:);
    scatter(ax,pts.rh_z,pts.rh_shap,7,navy,'filled','MarkerFaceAlpha',.14, ...
        'MarkerEdgeColor','none');
    scatter(ax,pts.ssr_z,pts.ssr_shap,7,ochre,'filled','MarkerFaceAlpha',.18, ...
        'MarkerEdgeColor','none');
    rh=plot(ax,lineData.z,lineData.RH,'-','Color',navy,'LineWidth',1.65);
    ssr=plot(ax,lineData.z,lineData.SSR,'--','Color',ochre,'LineWidth',1.6);
    p=crossings(crossings.state==k,:);
    if ~isempty(p)
        plot(ax,p.z,p.y,'kd','MarkerFaceColor','w','MarkerSize',4.4,'LineWidth',.9);
    end
    xlim(ax,[xMin 1.012]); xticks(ax,0:.2:1); xtickformat(ax,'%.1f');
    ylim(ax,[0 yMax]); yticks(ax,0:5:yMax);
    set(ax,'YGrid','on','GridColor',[.77 .79 .81],'GridAlpha',.27);
    if k<=2, ax.XTickLabel=[]; end
    if mod(k,2)==1
        ylabel(ax,'|SHAP| / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    panelTitle(ax,k,sprintf('%s   (n = %d)',headings(k),height(pts)),font);
end
symbol=scatter(ax,nan,nan,10,[.55 .57 .59],'filled');
makeLegend(ax,[rh ssr symbol],{'相对湿度局部均值','太阳辐射局部均值','站点日散点'},font);
commonLabel(f,[.155 .001 .79 .055],'极差标准化值 z（无量纲）',font,0);
exportFigure(f,output,'图10_极差标准化逐站日散点及贡献曲线');
end

function plotMinMax(output,font,ochre,navy,headings)
read=@(name) readtable(fullfile(output,'核验数据',name),'Encoding','UTF-8');
curve=read('极差标准化双曲线.csv');
roots=read('极差标准化交点核验.csv');
f=newFigure();
ymax=4*ceil(max([curve.RH;curve.SSR],[],'omitmissing')/4);
for k=1:4
    ax=panelAxes(f,k,'Times New Roman');
    v=curve(curve.state==k,:);
    rh=plot(ax,v.z,v.RH,'-o','Color',navy,'MarkerFaceColor',navy, ...
        'MarkerSize',3.9,'LineWidth',1.35);
    ssr=plot(ax,v.z,v.SSR,'--s','Color',ochre,'MarkerFaceColor','w', ...
        'MarkerSize',4.1,'LineWidth',1.25);
    p=roots(roots.state==k,:);
    if ~isempty(p)
        plot(ax,p.z,p.y,'kd','MarkerFaceColor','w','MarkerSize',4.6,'LineWidth',.9);
    end
    set(ax,'YGrid','on','GridColor',[.72 .75 .77],'GridAlpha',.32);
    xlim(ax,[0 1]); xticks(ax,0:.2:1); xtickformat(ax,'%.1f');
    ylim(ax,[0 ymax+.25]); yticks(ax,0:4:ymax);
    if k<=2, ax.XTickLabel=[]; end
    if mod(k,2)==1
        ylabel(ax,'平均 |SHAP| / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    panelTitle(ax,k,headings(k),font);
end
makeLegend(ax,[rh ssr],{'相对湿度贡献','太阳辐射贡献'},font);
commonLabel(f,[.155 .001 .79 .055],'极差标准化值 z（无量纲）',font,0);
exportFigure(f,output,'图9_极差标准化后的湿度与辐射贡献对比');
end

function plotSameSamples(output,font,ochre,navy,headings)
read=@(n) readtable(fullfile(output,'核验数据',n),'Encoding','UTF-8','TextType','string');
curve=read('湿度与辐射同样本曲线.csv');
cross=read('湿度与辐射同样本交点核验.csv');
curve=curve(curve.form=="magnitude",:);
cross=cross(cross.form=="magnitude",:);
fields=["Day_RH","Day_SSR"];
% ERA5 SSR is energy accumulated over one hour. Day_SSR uses its daily mean.
divisor=[1 3600];
labels=["相对湿度 / %","日均地表净太阳辐射通量 / (W·m^{-2})"];
xlimits={[35 100],[0 275]};
xtick={40:15:100,0:50:250};
f=figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 18.4 20.1]);
ymax=12.8;
assert(max([curve.humidity;curve.radiation],[],'omitmissing')<ymax);
accent=[.58 .25 .09];
for k=1:4
    ypos=.079+.208*(4-k);
    commonLabel(f,[.11 ypos+.150 .84 .030],headings(k),font,0);
    for j=1:2
        xpos=.124+.438*(j-1);
        ax=axes(f,'Position',[xpos ypos .385 .146],'FontName','Times New Roman','FontSize',9, ...
            'TickDir','out','TickLength',[.010 .010],'LineWidth',.6,'Box','off','Layer','top', ...
            'XColor',[.19 .19 .19],'YColor',[.19 .19 .19], ...
            'YGrid','on','GridColor',[.72 .75 .77],'GridAlpha',.32);
        hold(ax,'on');
        v=curve(curve.state==k & curve.axis==fields(j),:);
        p=cross(cross.state==k & cross.axis==fields(j),:);
        highlight=k==2 && j==1 && height(p)==2;
        if highlight
            bounds=p.x/divisor(j);
            patch(ax,[bounds(1) bounds(2) bounds(2) bounds(1)],[0 0 ymax ymax],[.98 .946 .91], ...
                'EdgeColor','none');
            for edge=bounds'
                xline(ax,edge,':','Color',[.75 .54 .40],'LineWidth',.7);
            end
        end
        rh=plot(ax,v.x/divisor(j),v.humidity,'-o','Color',navy,'MarkerFaceColor',navy, ...
            'MarkerSize',3.55,'LineWidth',1.35);
        ssr=plot(ax,v.x/divisor(j),v.radiation,'--s','Color',ochre,'MarkerFaceColor','w', ...
            'MarkerSize',3.65,'LineWidth',1.25);
        plot(ax,p.x/divisor(j),p.y,'kd','MarkerFaceColor','w','MarkerSize',4.55,'LineWidth',.95);
        if highlight
            plot(ax,[bounds(1),bounds(1),bounds(2),bounds(2)],[8.25 8.8 8.8 8.25], ...
                'Color',accent,'LineWidth',.85);
            text(ax,mean(bounds)-2.3,11.45,'辐射贡献较大（点估计）','HorizontalAlignment','center', ...
                'FontName',font,'FontSize',8.1,'Color',accent);
            for index=1:2
                text(ax,bounds(index),9.75,sprintf('%.1f%%',bounds(index)), ...
                    'HorizontalAlignment','center','FontName','Times New Roman','FontSize',8.1, ...
                    'Color',accent,'BackgroundColor','w','Margin',.6);
            end
        end
        xlim(ax,xlimits{j}); xticks(ax,xtick{j});
        ylim(ax,[0 ymax]); yticks(ax,0:3:12);
        if j==1
            ylabel(ax,'平均 |SHAP|','FontName',font,'FontSize',8.5);
        end
        if k==4
            xlabel(ax,labels(j),'FontName',font,'FontSize',9.6);
        end
        text(ax,.012,1.035,sprintf('(%c)',94+2*k+j),'Units','normalized', ...
            'FontName','Times New Roman','FontSize',9.5,'VerticalAlignment','middle');
    end
end
commonLabel(f,[.124 .914 .385 .027],'相对湿度（%）',font,0);
commonLabel(f,[.562 .914 .385 .027],'日均地表净太阳辐射通量（W·m^{-2}）',font,0);
dummy=plot(ax,nan,nan,'kd','MarkerFaceColor','w','MarkerSize',4.6,'LineWidth',.95);
leg=legend(ax,[rh ssr dummy],{'相对湿度贡献','太阳辐射贡献','候选交点'}, ...
    'Orientation','horizontal','FontName',font,'FontSize',9,'Box','off', ...
    'AutoUpdate','off','Units','normalized');
legendSize=leg.Position;
leg.Position=[(1-legendSize(3))/2 .966 legendSize(3) legendSize(4)];
exportFigure(f,output,'图8_相同湿度或辐射条件下的两条贡献曲线');
end

function plotPairedAxes(output,font,ochre,navy,headings)
read=@(name) readtable(fullfile(output,'核验数据',name),'Encoding','UTF-8');
data=read('湿度与辐射双轴曲线.csv');
ticks=read('湿度与辐射双轴刻度.csv');
cross=read('湿度与辐射交点核验.csv');
ymax=ceil(max([data.humidity_shap;data.solar_shap],[],'omitmissing'));
f=figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 18.8 15.4]);
for k=1:4
    left=.121+.455*mod(k-1,2);
    bottom=.124+.427*(k<=2);
    width=.374;
    height=.267;
    position=[left bottom width height];
    ax=axes(f,'Position',position,'FontName',font,'FontSize',8.8,'TickDir','out', ...
        'TickLength',[.012 .012],'LineWidth',.65,'Box','off','Layer','top','XColor',navy);
    hold(ax,'on');
    v=data(data.state==k,:);
    xt=ticks(ticks.state==k,:);
    pp=cross(cross.state==k,:);
    rh=plot(ax,v.percentile,v.humidity_shap,'-o','Color',navy,'MarkerFaceColor',navy, ...
        'MarkerSize',3.8,'LineWidth',1.25);
    ssr=plot(ax,v.percentile,v.solar_shap,'--s','Color',ochre,'MarkerFaceColor','w', ...
        'MarkerSize',4.1,'LineWidth',1.2);
    candidate=plot(ax,nan,nan,'kd','MarkerFaceColor','w','MarkerSize',5,'LineWidth',.95);
    if ~isempty(pp)
        plot(ax,pp.percentile,pp.strength,'kd','MarkerFaceColor','w','MarkerSize',5,'LineWidth',.95);
    end
    xlim(ax,[0 100]); ylim(ax,[0 ymax+.16]);
    yticks(ax,0:2:ymax);
    set(ax,'XTick',xt.percentile,'XTickLabel',compose('%.0f',xt.humidity));
    if mod(k,2)==1
        ylabel(ax,'平均 |SHAP| / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.6);
    end
    top=axes(f,'Position',position,'Color','none','XAxisLocation','top','YTick',[], ...
        'YColor','none','XColor',ochre,'TickDir','out','TickLength',[.012 .012], ...
        'FontName',font,'FontSize',8.8,'LineWidth',.65,'Box','off');
    set(top,'XLim',[0 100],'XTick',xt.percentile,'XTickLabel',compose('%.1f',xt.solar/1e5));
    linkaxes([ax top],'x');
    commonLabel(f,[left bottom+height+.071 width .035],sprintf('(%c) %s',96+k,headings(k)),font,0);
end
makeLegend(ax,[rh ssr candidate],{'下轴  相对湿度 / %','上轴  太阳辐射（原表值 ÷ 10^{5}）','候选交点'},font);
commonLabel(f,[.12 .013 .83 .045],'上下轴按各自在本情景内的分位位置对齐',font,0);
exportFigure(f,output,'图7_相对湿度和太阳辐射双轴贡献对比');
end

function plotOwnAxes(data,output,font,ochre,navy,headings)
curves=readtable(fullfile(data,'self','self_curves.csv'),'Encoding','UTF-8','TextType','string');
roots=readtable(fullfile(data,'self','self_candidates.csv'),'Encoding','UTF-8','TextType','string');
variables=["相对湿度","太阳辐射"];
labels=["相对湿度 / %","太阳辐射（原表值 ÷ 10^{5}）"];
scales=[1 1e5];
xlimits={[35 100],[0 9.5]};
xsteps={40:15:100,0:2:8};
curveColors=[navy;ochre];
fillColors=[.84 .90 .95;.97 .88 .81];
f=figure('Color','w','Visible','off','Units','centimeters','Position',[1 1 18.2 20]);
for k=1:4
    for j=1:2
        xpos=.127+.438*(j-1);
        ypos=.080+.205*(4-k);
        ax=axes(f,'Position',[xpos ypos .382 .155],'FontName',font,'FontSize',8.5, ...
            'TickDir','out','TickLength',[.012 .012],'LineWidth',.65,'Box','off','Layer','top');
        hold(ax,'on');
        v=curves(curves.state==k & curves.feature==variables(j),:);
        x=v.x/scales(j);
        good=find(isfinite(v.y)&isfinite(v.lo)&isfinite(v.hi));
        runs=splitRuns(good);
        for run=1:numel(runs)
            ii=runs{run};
            patch(ax,[x(ii);flipud(x(ii))],[v.lo(ii);flipud(v.hi(ii))],fillColors(j,:), ...
                'EdgeColor','none');
        end
        yline(ax,0,':','Color',[.30 .30 .30],'LineWidth',.8);
        plot(ax,x,v.y,'-o','Color',curveColors(j,:),'MarkerFaceColor',curveColors(j,:), ...
            'MarkerSize',3.5,'LineWidth',1.2);
        candidate=roots(roots.state==k & roots.feature==variables(j) & isfinite(roots.x) & ...
            roots.hits>=80 & strcmpi(string(roots.bins_ok),"true") & strcmpi(string(roots.gases_ok),"true"),:);
        for a=1:height(candidate)
            plot(ax,[candidate.lo(a) candidate.hi(a)]/scales(j),[0 0],'k-','LineWidth',1.45);
            plot(ax,candidate.x(a)/scales(j),0,'kd','MarkerFaceColor','w','MarkerSize',4.8,'LineWidth',.95);
        end
        xlim(ax,xlimits{j}); xticks(ax,xsteps{j});
        ylim(ax,[-16.8 7]); yticks(ax,-15:5:5);
        if k==4
            xlabel(ax,labels(j),'FontName',font,'FontSize',9.3);
        else
            ax.XTickLabel=[];
        end
        if j==1
            ylabel(ax,'平均 SHAP / PM_{2.5} 原表尺度','FontName',font,'FontSize',8.5);
        end
        panelTitle(ax,2*(k-1)+j,headings(k),font);
    end
end
commonLabel(f,[.126 .865 .382 .039],'相对湿度',font,0);
commonLabel(f,[.564 .865 .382 .039],'太阳辐射',font,0);
pMean=plot(ax,nan,nan,'-o','Color',[.18 .18 .18],'MarkerFaceColor',[.18 .18 .18],'MarkerSize',3.5,'LineWidth',1.2);
pBand=patch(ax,nan,nan,[.87 .87 .87],'EdgeColor','none');
pRoot=plot(ax,nan,nan,'k-d','MarkerFaceColor','w','MarkerSize',4.8,'LineWidth',.95);
makeLegend(ax,[pMean pBand pRoot],{'分组均值','逐档 95% 重抽样区间','过零候选及位置区间'},font);
exportFigure(f,output,'图6_相对湿度和太阳辐射自身取值的SHAP曲线');
end

function ax=panelAxes(f,k,font)
x=.118+.46*mod(k-1,2);
y=.115+.404*(k<=2);
ax=axes(f,'Position',[x y .388 .328],'FontName',font,'FontSize',8.4, ...
    'TickDir','out','TickLength',[.012 .012],'LineWidth',.65,'Box','off','Layer','top');
hold(ax,'on');
end

function panelTitle(ax,k,label,font)
title(ax,sprintf('(%c) %s',96+k,label),'FontName',font,'FontSize',9.2,'FontWeight','normal');
end

function makeLegend(ax,handles,labels,font)
leg=legend(ax,handles,labels,'Orientation','horizontal','FontName',font,'FontSize',8, ...
    'Box','off','AutoUpdate','off','Units','normalized');
p=leg.Position;
leg.Position=[(1-p(3))/2 .922 p(3) p(4)];
end

function commonLabel(f,rect,label,font,rotation)
annotation(f,'textbox',rect,'String',label,'Interpreter','tex','FontName',font, ...
    'FontSize',9.5,'EdgeColor','none','HorizontalAlignment','center','VerticalAlignment','middle','Rotation',rotation);
end

function runs=splitRuns(idx)
starts=[1;find(diff(idx)>1)+1]; ends=[starts(2:end)-1;numel(idx)];
runs=arrayfun(@(a,b)idx(a:b),starts,ends,'UniformOutput',false);
end

function exportFigure(f,output,name)
drawnow;
base=fullfile(output,name);
exportgraphics(f,[base '.png'],'Resolution',600);
exportgraphics(f,[base '.pdf'],'ContentType','vector');
savefig(f,[base '.fig']);
close(f);
end
