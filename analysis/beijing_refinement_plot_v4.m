function beijing_refinement_plot_v4
% Fixed-size journal figures from complete independently audited comparisons.
root='E:/2026论文3/outputs/beijing_refinement_20261118/result_summary';
assert(isfile(fullfile(root,'summary_complete.json')));
out=fullfile(root,'figures');if ~isfolder(out),mkdir(out);end
m=readData(fullfile(root,'总体性能_区分R与R2.csv'));
g=readData(fullfile(root,'总体RMSE改善与95区间.csv'));
r=readData(fullfile(root,'原Kmeans八类_配对误差改善.csv'));
routes=["original39_XGB","leafwise_XGB","trend_residual_XGB",...
    "inner_selected","transport_matched","transport_nested","positive_trend_XGB"];
names=["原气象模型","叶优先生长","时间基线＋残差","内层选择A或B","加输送·原配置","加输送·内层调参","正值时间基线＋残差"];
colors=[.25 .28 .31;.08 .38 .61;.80 .34 .09;.45 .27 .60;.08 .49 .37;.72 .15 .24;.03 .48 .58];
nr=numel(routes);
r2lo=min(0,floor(min(m.R2)*10)/10);r2hi=max(.9,ceil(max(m.R2)*10)/10+.1);
f=paper(17,14.2);
for j=1:2
    if j==1,task="historical";x=.32;heading='(a) 历史留月块重建';else,task="forward";x=.70;heading='(b) 逐年向前验证';end
    a=axesStyle(f,[x .60 .25 .31]);hold(a,'on');v=zeros(nr,1);n=zeros(nr,1);
    for k=1:nr
        z=m(m.task==task & m.route==routes(k),:);assert(height(z)==1);
        v(k)=z.R2;n(k)=z.n;
        plot(a,v(k),k,'o','Color',colors(k,:),'MarkerFaceColor',colors(k,:),...
            'MarkerSize',4.5,'LineWidth',.9);
    end
    lo=r2lo;hi=r2hi;
    set(a,'XLim',[lo hi],'YLim',[.4 nr+.6],'YDir','reverse','YTick',1:nr);
    if j==1,set(a,'YTickLabel',names);else,set(a,'YTickLabel',[]);end
    for k=1:nr
        text(a,v(k)+.025*(hi-lo),k,sprintf('%.3f',v(k)),...
            'FontName','Times New Roman','FontSize',8,'VerticalAlignment','middle');
    end
    xlabel(a,'R^2','FontName','Times New Roman','Interpreter','tex');
    title(a,{heading,sprintf('n = %s',commas(n(1)))},'FontName','宋体',...
        'FontWeight','normal','FontSize',9,'Interpreter','tex');
    a=axesStyle(f,[x .13 .25 .31]);hold(a,'on');limit=[];
    for k=2:nr
        z=g(g.task==task & g.route==routes(k) & g.block_days==14,:);assert(height(z)==1);
        plot(a,[z.RMSE_gain_lo95 z.RMSE_gain_hi95],[k-1 k-1],'-',...
            'Color',colors(k,:),'LineWidth',1.1);
        plot(a,z.RMSE_gain,k-1,'o','Color',colors(k,:),'MarkerFaceColor',colors(k,:),...
            'MarkerSize',4.3,'LineWidth',.9);
        limit=[limit;z.RMSE_gain_lo95;z.RMSE_gain_hi95]; %#ok<AGROW>
    end
    span=max(max(limit)-min(limit),.5);low=min(0,min(limit))-.10*span;high=max(0,max(limit))+.15*span;
    xline(a,0,':','Color',[.3 .3 .3],'LineWidth',.6);
    set(a,'YLim',[.4 nr-.4],'YDir','reverse','YTick',1:nr-1,'XLim',[low high]);
    if j==1,set(a,'YTickLabel',names(2:end));else,set(a,'YTickLabel',[]);end
    xlabel(a,{'RMSE降低 / (\mu g\cdot m^{-3})','正值表示误差降低'},'FontName','宋体','Interpreter','tex');
    title(a,sprintf('(%c) 配对RMSE改善',char('b'+j)),...
        'FontName','宋体','FontWeight','normal','FontSize',9,'Interpreter','none');
end
savePaper(f,out,'Fig01_进一步优化的完整时间验证');

% Retain the original seasonal K-means labels for every route.
groups=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
if ~all(ismember(groups,unique(r.group)))
    error('Unexpected original regime code. Use the actual immutable label mapping, not guessed replacements.');
end
labels=["春C1","春C2","夏C1","夏C2","秋C1","秋C2","冬C1","冬C2"];
vals=nan(nr-1,8,2);marks=false(nr-1,8,2);
for j=1:2
    if j==1,task="historical";else,task="forward";end
    for k=2:nr
        for c=1:8
            z=r(r.task==task & r.route==routes(k) & r.group==groups(c),:);assert(height(z)==1);
            vals(k-1,c,j)=z.RMSE_gain;marks(k-1,c,j)=z.RMSE_gain_lo95>0 || z.RMSE_gain_hi95<0;
        end
    end
end
extent=max(abs(vals),[],'all');assert(isfinite(extent)&&extent>0);
f=paper(17,11.6);
for j=1:2
    if j==1,y=.58;heading='(a) 历史留月块重建';else,y=.17;heading='(b) 逐年向前验证';end
    a=axesStyle(f,[.29 y .60 .29]);imagesc(a,vals(:,:,j),[-extent extent]);
    colormap(a,diverging());set(a,'XTick',1:8,'XTickLabel',labels,'YTick',1:nr-1,...
        'YTickLabel',names(2:end),'YDir','reverse','TickLength',[0 0],'Layer','top');
    for k=1:nr-1
        for c=1:8
            value=vals(k,c,j);color=[.10 .10 .10];if abs(value)>.62*extent,color=[1 1 1];end
            suffix='';if marks(k,c,j),suffix='*';end
            text(a,c,k,sprintf('%.2f%s',value,suffix),'FontName','Times New Roman',...
                'FontSize',7.3,'Color',color,'HorizontalAlignment','center','VerticalAlignment','middle');
        end
    end
    title(a,heading,'FontName','宋体','FontWeight','normal','FontSize',9);
end
cb=colorbar(a,'Position',[.92 .17 .017 .70]);
cb.FontName='Times New Roman';cb.FontSize=8;
cb.Label.String='配对RMSE降低 / (\mu g\cdot m^{-3})';cb.Label.Interpreter='tex';cb.Label.FontName='宋体';
annotation(f,'textbox',[.29 .015 .62 .075],'String',...
    '正值表示改善；*表示2000次14日整日期块95%区间不跨0。C1/C2沿用原分季K-means编号。',...
    'FontName','宋体','FontSize',7.5,'EdgeColor','none','Interpreter','none');
savePaper(f,out,'Fig02_原气象类别内的优化效果');
fid=fopen(fullfile(out,'图注.txt'),'w','n','UTF-8');assert(fid>=0);
fprintf(fid,'%s\n\n',...
    '图1 北京PM2.5进一步优化的时间验证。(a、c)全部118344条目标有效站点日，五外折按整月留出并缓冲14日；(b、d)84367条2018—2024研究年逐年向前留出记录，每折仅使用更早数据。所有路线观测键一致。原路线含39项非站点特征及70项站点编码，39项含气象、时间和空间控制。上排为真正的R²=1−SSE/SST并共享横轴范围，下排为相对原路线的配对RMSE降低；线段为2000次14日整日期块95%区间，正值表示误差降低。内层选择A或B仅由各外折训练期内部误差选择；新增输送两路线分别固定原配置和独立内层调参。',...
    '图2 原分季K-means气象类别内的优化效果。标签沿用原风速、圆周风向、边界层高度聚类，未按新模型重新分群；同日全部目标有效站点记录保留。数字为原气象模型RMSE减新路线RMSE，颜色使用两任务共享的真实最大绝对值对称范围。星号表示固定预测的2000次14日整日期块95%区间不跨0；区间未经多重比较调整，不是机制因果检验。');
fclose(fid);
end
function t=readData(p)
o=detectImportOptions(p,'Encoding','UTF-8');o.VariableNamingRule='preserve';t=readtable(p,o);
for k=1:width(t),if iscell(t.(k)),t.(k)=string(t.(k));end,end
end
function f=paper(w,h)
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 w h],...
    'PaperUnits','centimeters','PaperSize',[w h],'PaperPosition',[0 0 w h],...
    'PaperPositionMode','manual','Renderer','painters','InvertHardcopy','off');
end
function a=axesStyle(f,p)
a=axes(f,'Position',p,'FontName','宋体','FontSize',8,'LineWidth',.65,...
    'Box','off','TickDir','out','TickLength',[.018 .018],'Color','white');
end
function savePaper(f,out,name)
drawnow;stem=fullfile(out,name);print(f,[stem '.png'],'-dpng','-r600','-painters');
print(f,[stem '.pdf'],'-dpdf','-painters');print(f,[stem '.svg'],'-dsvg','-painters');savefig(f,[stem '.fig']);close(f);
fprintf('REFINEMENT_PUBLICATION_FIGURE %s\n',name);
end
function c=diverging()
n=128;blue=[.10 .34 .60];white=[.98 .98 .96];red=[.73 .16 .20];
c=[blue+(white-blue).*linspace(0,1,n)';white+(red-white).*linspace(0,1,n)'];
end
function s=commas(n)
s=regexprep(sprintf('%d',n),'\d(?=(\d{3})+$)','$&,');
end
