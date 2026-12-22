function beijing_paper_plots(startAt)
% Publication figures from complete, independently verified Beijing OOF data.
if nargin<1,startAt=1;end
r='E:/2026论文3/outputs/beijing_analysis_20261116';
out=fullfile(r,'figures');if ~isfolder(out),mkdir(out);end
set(groot,'defaultAxesFontName','Times New Roman','defaultAxesFontSize',8, ...
    'defaultAxesLineWidth',.55,'defaultAxesTickDir','out','defaultTextInterpreter','none');

targets=["CPM","CO3"];
if startAt<=5
% Full-population density, never a random scatter used for reported metrics.
d=loadcsv(fullfile(r,'evaluation','观测预测密度图_全量分箱计数.csv'));
m=loadcsv(fullfile(r,'evaluation','模型整体分季逐年独立复算指标.csv'));
f=paper(17,8.3);positions=[.12 .19 .32 .70;.57 .19 .32 .70];targets=["CPM","CO3"];
for t=1:2
    z=d(d.target==targets(t)&d.strategy=="xgb_global",:);a=axes(f,'Position',positions(t,:));hold(a,'on');
    scatter(a,(z.observed_left+z.observed_right)/2,(z.predicted_left+z.predicted_right)/2, ...
        6,log10(z.n),'s','filled');
    lim=[min(z.axis_min) max(z.axis_max)];plot(a,lim,lim,'k--','LineWidth',.7);
    xlim(a,lim);ylim(a,lim);axis(a,'square');clim(a,[0 3]);box(a,'off');
    colormap(a,parula(256));
    q=m(m.target==targets(t)&m.spec=="weather"&m.scope=="all"&m.strategy=="xgb_global",:);
    text(a,.05,.95,sprintf('n = %s\nR^2 = %.3f\nRMSE = %.2f',commas(q.n),q.R2,q.RMSE), ...
        'Units','normalized','VerticalAlignment','top','FontName','Times New Roman','FontSize',8,'Interpreter','tex');
    xlabel(a,'观测浓度 / (μg·m^{-3})','FontName','宋体','Interpreter','tex');
    ylabel(a,'时间外预测浓度 / (μg·m^{-3})','FontName','宋体','Interpreter','tex');
    if t==1,label='(a) PM_{2.5}';else,label='(b) O_3 MDA8';end
    title(a,label,'FontName','Times New Roman','FontSize',9,'FontWeight','normal','Interpreter','tex');
end
c=colorbar(a,'Position',[.92 .25 .015 .55]);c.Label.String='log_{10}(站点日数)';c.Label.FontName='宋体';c.Label.Interpreter='tex';
savepaper(f,out,'Fig05_北京双目标时间外预测');
end

% Exact grouped TreeSHAP; scatter display only is sampled, all ranks are full OOF.
if startAt<=6
s=loadcsv(fullfile(r,'explanations','SHAP摘要_散点绘图数据.csv'));
f=paper(17,11.8);
for t=1:2
    a=axes(f,'Position',[.205+(t-1)*.485 .18 .265 .73]);
    z=s(s.target==targets(t)&s.spec=="weather",:);
    shapPanel(a,z,14);
    if t==1,label='(a) PM_{2.5}';else,label='(b) O_3 MDA8';end
    title(a,label,'FontName','Times New Roman','Interpreter','tex','FontWeight','normal','FontSize',9);
end
colorbarRank(f);savepaper(f,out,'Fig06_北京双目标SHAP摘要');
f=paper(8.5,11.8);a=axes(f,'Position',[.36 .14 .56 .77]);
shapPanel(a,s(s.target=="CPM"&s.spec=="conditional_O3",:),14);
title(a,'PM_{2.5}  同日O_3条件模型','FontName','宋体','Interpreter','tex','FontWeight','normal','FontSize',9);
savepaper(f,out,'FigS2_北京同日臭氧条件模型SHAP');
end

% Within-regime explanatory structure. Common paired cohort, common denominator.
c=loadcsv(fullfile(r,'explanations','各气象类别内双目标贡献.csv'));
c=c(c.cohort=="paired_targets"&c.is_weather==1&c.strategy=="xgb_global",:);
codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
names=["春C1","春C2","夏C1","夏C2","秋C1","秋C2","冬C1","冬C2"];
features=unique(c.feature_group(c.weather_rank<=3),'stable');
% Place related meteorological terms together without changing their ranks.
desired=["相对湿度","边界层高度","前期边界层高度","前期降水","海平面气压","近地面风向","气温","太阳辐射","前期太阳辐射"];
features=desired(ismember(desired,features));
f=paper(17,14.5);
for t=1:2
    z=c(c.target==targets(t),:);v=nan(numel(features),8);ranks=v;
    for j=1:8
        part=z(z.Regime_code==codes(j),:);den=sum(part.mean_abs_SHAP);
        for i=1:numel(features)
            row=part(part.feature_group==features(i),:);
            v(i,j)=100*row.mean_abs_SHAP/den;ranks(i,j)=row.weather_rank;
        end
    end
    a=axes(f,'Position',[.22 .555-(t-1)*.455 .64 .365]);imagesc(a,v);hold(a,'on');clim(a,[0 45]);
    colormap(a,parula(256));set(a,'YTick',1:numel(features),'YTickLabel',features, ...
        'XTick',1:8,'XTickLabel',names,'FontName','宋体','FontSize',8,'TickLength',[0 0],'Box','off');
    for i=1:numel(features)
        for j=1:8
            if ranks(i,j)<=3
                color='w';if v(i,j)>31,color='k';end
                text(a,j,i,sprintf('%.1f',v(i,j)),'HorizontalAlignment','center','Color',color, ...
                    'FontName','Times New Roman','FontSize',8);
                if ranks(i,j)==1,rectangle(a,'Position',[j-.48 i-.48 .96 .96],'EdgeColor','k','LineWidth',1.1);end
            end
        end
    end
    for x=[2.5 4.5 6.5],xline(a,x,'w-','LineWidth',1.3);end
    if t==1,label='(a) PM_{2.5}';else,label='(b) O_3 MDA8';end
    title(a,label,'FontName','Times New Roman','Interpreter','tex','FontWeight','normal','FontSize',9);
end
b=colorbar(a,'Position',[.89 .16 .015 .68]);b.Label.String='气象组内相对贡献 / %';b.Label.FontName='宋体';
savepaper(f,out,'Fig07_北京各气象类别内变量贡献');

% Exact 2Phi interaction on physical axes; all held-out rows included.
i=loadcsv(fullfile(r,'interactions','全OOF交互热力图_物理边界与样本支持.csv'));
seasons=["全部","春季","夏季","秋季","冬季"];
f=paper(17,13.6);pos=[.08 .58 .33 .34;.56 .58 .32 .34;.08 .105 .245 .31;.39 .105 .245 .31;.70 .105 .245 .31];
for k=1:5
    a=axes(f,'Position',pos(k,:));hold(a,'on');z=i(i.season==seasons(k),:);
    colormap(a,diverging(257));clim(a,[-3 3]);
    for n=1:height(z)
        xx=[z.o3_low(n) z.o3_high(n) z.o3_high(n) z.o3_low(n)];
        yy=[z.rh_low(n) z.rh_low(n) z.rh_high(n) z.rh_high(n)];
        if z.supported(n)
            patch(a,xx,yy,z.pair_2phi_mean(n),'EdgeColor','none');
        else
            patch(a,xx,yy,[.9 .9 .9],'EdgeColor',[.82 .82 .82],'LineWidth',.2);
            plot(a,xx([1 3]),yy([1 3]),'Color',[.65 .65 .65],'LineWidth',.35);
        end
    end
    xlim(a,[0 350]);ylim(a,[0 100]);set(a,'XTick',0:100:300,'YTick',0:25:100,'Layer','top');
    xlabel(a,'O_3 MDA8 / (μg·m^{-3})','FontName','Times New Roman','Interpreter','tex','FontSize',8);
    ylabel(a,'相对湿度 / %','FontName','宋体','FontSize',8);
    title(a,sprintf('(%c) %s','a'+k-1,seasons(k)),'FontName','宋体','FontSize',8.5,'FontWeight','normal');
end
b=colorbar(a,'Position',[.91 .58 .012 .34]);b.Label.String='平均交互贡献 2Φ / (μg·m^{-3})';b.Label.FontName='宋体';b.Label.Interpreter='tex';
savepaper(f,out,'Fig08_北京湿度与臭氧精确交互');

% Teacher's common-model two-city SHAP comparison, original Changsha output intact.
file=fullfile(r,'comparison','双城纯XGB_SHAP摘要散点_仅展示抽样.csv');
if isfile(file)
    s=loadcsv(file);cities=["长沙","北京"];f=paper(17,20.5);
    for t=1:2
        rowAxes=gobjects(1,2);
        for city=1:2
            a=axes(f,'Position',[.205+(city-1)*.485 .59-(t-1)*.46 .265 .34]);
            rowAxes(city)=a;
            z=s(s.target==targets(t)&s.city==cities(city),:);shapPanel(a,z,12);
            if t==1,poll='PM_{2.5}';else,poll='O_3 MDA8';end
            title(a,sprintf('(%c) %s  %s','a'+(t-1)*2+city-1,cities(city),poll), ...
                'FontName','宋体','Interpreter','tex','FontWeight','normal','FontSize',9);
        end
        common=[min(arrayfun(@(q)q.XLim(1),rowAxes)) max(arrayfun(@(q)q.XLim(2),rowAxes))];
        for a=rowAxes,xlim(a,common);end
    end
    colorbarRank(f);savepaper(f,out,'Fig09_长沙北京纯XGB_SHAP摘要对照');
end

% Repair the saved supplement legend only, preserving the underlying plotted data.
file=fullfile(r,'clustering','figures','FigS1_北京聚类类别数与日期块稳定性.fig');
if isfile(file)
    f=openfig(file,'invisible');l=findobj(f,'Type','Legend');
    for k=1:numel(l),if l(k).Position(1)<.5,l(k).Location='northeast';end,end
    savepaper(f,fullfile(r,'clustering','figures'),'FigS1_北京聚类类别数与日期块稳定性');
end
end

function t=loadcsv(path)
t=readtable(path,'Encoding','UTF-8','TextType','string','VariableNamingRule','preserve');
for name=["is_weather","supported"]
    if ismember(name,string(t.Properties.VariableNames)) && isstring(t.(name))
        t.(name)=ismember(lower(t.(name)),["true","1"]);
    end
end
end
function f=paper(w,h)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[2 2 w h],'Renderer','painters');
f.PaperUnits='centimeters';f.PaperPosition=[0 0 w h];f.PaperSize=[w h];
end
function shapPanel(a,z,nshow)
hold(a,'on');
if ismember('rank',z.Properties.VariableNames)
    r=unique(z(:,{'feature_group','rank','mean_abs_all_OOF'}),'rows');r=sortrows(r,'mean_abs_all_OOF','descend');
else
    r=unique(z(:,{'feature_group','mean_abs_all_OOF'}),'rows');r=sortrows(r,'mean_abs_all_OOF','descend');
end
r=r(1:min(nshow,height(r)),:);rng(20261116);
for k=1:height(r)
    part=z(z.feature_group==r.feature_group(k),:);v=part.SHAP;v=v(:);
    % Display reduction only; ranks and mean absolute effects use full OOF.
    if height(part)>1400
        ids=sort(randperm(height(part),1400));part=part(ids,:);v=part.SHAP;
    end
    jitter=swarm(v);color=part.color_value;
    if all(ismissing(color)|isnan(color))
        scatter(a,v,k+jitter,3,[.47 .49 .52],'filled');
    else
        finite=isfinite(color);[~,~,ix]=unique(color(finite));counts=accumarray(ix,1);
        midranks=(cumsum(counts)-counts/2)/sum(counts);ranks=nan(size(color));ranks(finite)=midranks(ix);
        scatter(a,v(finite),k+jitter(finite),3,ranks(finite),'filled');
        if any(~finite),scatter(a,v(~finite),k+jitter(~finite),3,[.47 .49 .52],'filled');end
    end
end
xline(a,0,'Color',[.35 .35 .35],'LineWidth',.65);
set(a,'YDir','reverse','YTick',1:height(r),'YTickLabel',strrep(r.feature_group,'同日O₃','同日O3'), ...
    'FontName','宋体','FontSize',7.6,'YLim',[.3 height(r)+.7],'Box','off','TickLength',[.012 .012]);
xlabel(a,'SHAP贡献 / (μg·m^{-3})','FontName','宋体','Interpreter','tex','FontSize',8);
colormap(a,diverging(256));clim(a,[0 1]);
end
function j=swarm(v)
% Deterministic local stacking widens dense regions and preserves every point.
lo=min(v);hi=max(v);edges=linspace(lo-1e-8,hi+1e-8,81);bins=discretize(v,edges);j=zeros(size(v));
counts=accumarray(bins,1,[80 1]);mx=max(counts);
for k=1:80
    ids=find(bins==k);n=numel(ids);if n==0,continue,end
    ids=ids(randperm(n));j(ids)=linspace(-.35,.35,n)*(n/mx)^.5;
end
end
function colorbarRank(f)
a=axes(f,'Position',[.38 .025 .28 .012],'Visible','off');colormap(a,diverging(256));clim(a,[0 1]);
c=colorbar(a,'southoutside','Position',[.38 .035 .28 .009]);c.Ticks=[0 1];c.TickLabels={'低','高'};
c.FontName='宋体';c.FontSize=7;c.Label.String='变量取值的经验分位数';c.Label.FontSize=7;
end
function c=diverging(n)
anchors=[32 79 130;114 167 202;247 247 244;226 137 101;168 37 43]/255;
c=interp1(linspace(0,1,5),anchors,linspace(0,1,n));
end
function savepaper(f,out,name)
bars=findobj(f,'Type','ColorBar');
for b=bars'
    if b.Position(4)>b.Position(3)
        labelX=min(4.5,(.96-b.Position(1))/b.Position(3));
        b.Label.Units='normalized';b.Label.Position=[labelX .5 0];b.Label.FontSize=8;
    end
end
print(f,fullfile(out,[name '.png']),'-dpng','-r600','-painters');
print(f,fullfile(out,[name '.pdf']),'-dpdf','-painters');
print(f,fullfile(out,[name '.svg']),'-dsvg');savefig(f,fullfile(out,[name '.fig']));close(f);
end
function t=commas(n)
t=char(string(n));t=regexprep(t,'(?<=\d)(?=(\d{3})+$)',',');
end
