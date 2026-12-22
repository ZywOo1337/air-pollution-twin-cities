function beijing_refinement_shap_plot_v4(route)
% Explicit pure-tree route only; run after actual full-OOF SHAP is complete.
assert(nargin==1 && ismember(string(route),["A_leafwise","C_matched","C_nested"]));
root='E:/2026论文3/outputs/beijing_refinement_20261118';
folder=fullfile(root,'explanations',char(route));assert(isfile(fullfile(folder,'complete.json')));
gate=jsondecode(fileread(fullfile(folder,'complete.json')));assert(strcmp(gate.status,'complete'));
p=jsondecode(fileread(fullfile(folder,'protocol.json')));
assert(strcmp(gate.route,route)&&strcmp(gate.explanation_protocol_signature,p.signature));
audit=jsondecode(fileread(fullfile(folder,'independent_explanation_audit.json')));
assert(strcmp(audit.status,'passed')&&strcmp(audit.route,route));
assert(strcmp(audit.explanation_protocol_signature,p.signature));
assert(strcmp(audit.explanation_complete_sha256,fileSHA(fullfile(folder,'complete.json'))));
input=fullfile(folder,'group_contributions_all_season_regime.csv');
assert(strcmp(fileSHA(input),gate.files.(matlab.lang.makeValidName('group_contributions_all_season_regime.csv'))));
o=detectImportOptions(input,'Encoding','UTF-8');
o.VariableNamingRule='preserve';t=readtable(input,o);
for k=1:width(t),if iscell(t.(k)),t.(k)=string(t.(k));end,end
allrow=t(t.scope=="all" & t.n_rows==118344,:);cohort=unique(allrow.cohort);assert(numel(cohort)==1);
z=t(t.cohort==cohort & t.scope=="Regime_code" & t.kind=="weather",:);
codes=["SPR-C1","SPR-C2","SUM-C1","SUM-C2","AUT-C1","AUT-C2","WIN-C1","WIN-C2"];
labels=["春C1","春C2","夏C1","夏C2","秋C1","秋C2","冬C1","冬C2"];
selected=unique(z.feature_group(z.rank_within_kind<=3),'stable');
weights=zeros(numel(selected),1);
for k=1:numel(selected)
    a=allrow(allrow.feature_group==selected(k),:);assert(height(a)==1);weights(k)=a.mean_abs_SHAP;
end
[~,order]=sort(weights,'descend');selected=selected(order);
ny=numel(selected);values=nan(ny,8);rank=nan(ny,8);counts=zeros(1,8);
plotdata=z([],:);
for j=1:8
    for k=1:ny
        a=z(z.scope_label==codes(j) & z.feature_group==selected(k),:);assert(height(a)==1);
        values(k,j)=a.contribution_pct_weather;rank(k,j)=a.rank_within_kind;
        counts(j)=a.n_rows;plotdata=[plotdata;a]; %#ok<AGROW>
    end
end
ng=unique(z.n_weather_groups);assert(numel(ng)==1);
out=fullfile(root,'result_summary','figures');if ~isfolder(out),mkdir(out);end
h=max(9,ny*.49+3.0);
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 17 h],...
    'PaperUnits','centimeters','PaperSize',[17 h],'PaperPosition',[0 0 17 h],...
    'PaperPositionMode','manual','Renderer','painters','InvertHardcopy','off');
a=axes(f,'Position',[.29 .29 .59 .61],'FontName','宋体','FontSize',8,...
    'LineWidth',.65,'Box','on','TickLength',[0 0],'Layer','top');
imagesc(a,values,[0 max(values,[],'all')]);
set(a,'TickLength',[0 0],'Layer','top');
base=[.99 .97 .88;.98 .78 .40;.90 .39 .12;.59 .05 .11];
map=interp1(linspace(0,1,4),base,linspace(0,1,256));colormap(a,map);
set(a,'YTick',1:ny,'YTickLabel',selected,'XTick',1:8,'XTickLabel',labels,'YDir','reverse');
hold(a,'on');
for j=1:8
    for k=1:ny
        if rank(k,j)<=3
            color=[.08 .08 .08];if values(k,j)>.60*max(values,[],'all'),color=[1 1 1];end
            text(a,j,k,sprintf('%.1f',values(k,j)),'FontName','Times New Roman',...
                'FontSize',8,'Color',color,'HorizontalAlignment','center','VerticalAlignment','middle');
            if rank(k,j)==1
                rectangle(a,'Position',[j-.45 k-.45 .9 .9],'EdgeColor',[.08 .08 .08],'LineWidth',1.1);
            end
        end
    end
    annotation(f,'textbox',[.29+(j-1)*.59/8 .18 .59/8 .04],...
        'String',commas(counts(j)),'FontName','Times New Roman','FontSize',7,...
        'HorizontalAlignment','center','VerticalAlignment','middle','EdgeColor','none','Margin',0);
end
annotation(f,'textbox',[.25 .18 .04 .04],'String','n =','FontName','Times New Roman',...
    'FontSize',7.5,'HorizontalAlignment','right','VerticalAlignment','middle','EdgeColor','none','Margin',0);
cb=colorbar(a,'Position',[.91 .29 .016 .61]);cb.FontName='Times New Roman';cb.FontSize=8;
cb.Label.String='类别内相对气象贡献 / %';cb.Label.FontName='宋体';
title(a,sprintf('各气象类别内的模型气象贡献（%d个天气组）',ng),...
    'FontName','宋体','FontSize',9,'FontWeight','normal');
annotation(f,'textbox',[.29 .015 .64 .115],'String',...
    '数字标注各类前三，黑框表示第一；图示为前三名变量组的并集，分母含全部天气组。',...
    'FontName','宋体','FontSize',7.5,'EdgeColor','none','Interpreter','none');
stem=fullfile(out,['Fig03_' char(route) '_原气象类别内贡献']);drawnow;
print(f,[stem '.png'],'-dpng','-r600','-painters');print(f,[stem '.pdf'],'-dpdf','-painters');
print(f,[stem '.svg'],'-dsvg','-painters');savefig(f,[stem '.fig']);close(f);
writetable(plotdata,fullfile(out,['Fig03_' char(route) '_作图数据.csv']),'Encoding','UTF-8');
fid=fopen(fullfile(out,['Fig03_' char(route) '_图注.txt']),'w','n','UTF-8');assert(fid>=0);
fprintf(fid,'图3 新纯树路线%s在原分季K-means类别内的相对气象贡献。统计使用全部118344条目标有效OOF站点日，训练与解释均保留全部有效站点记录。分组SHAP先在每行有符号合并，再取绝对值求均值，天气分母为本模型全部%d个预定义天气组的平均绝对分组SHAP之和；时间和站点控制另列。色标为真实份额，数字标注每类前三，黑框标第一；图示为八类前三并集，图示各列不要求合计100%%。C1/C2沿用原分季类别，跨季不直接对应。A的天气分母21组、C的28组，份额不能当作同分母增减；完整原尺度mean|SHAP|、有符号均值和115891共同队列均另表保存。该图表示模型贡献大小，不是污染浓度组成或因果效应；未重新估计旧RH–O3阈值。\n',char(route),ng);
fclose(fid);
end
function s=commas(n)
s=regexprep(sprintf('%d',n),'\d(?=(\d{3})+$)','$&,');
end
function h=fileSHA(path)
fid=fopen(path,'rb');assert(fid>=0);bytes=fread(fid,Inf,'*uint8');fclose(fid);
md=java.security.MessageDigest.getInstance('SHA-256');md.update(typecast(bytes,'int8'));
h=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
