function beijing_paired_chemistry_plot_v5
% Publication figure only after both independent paired-information audits.
% This function never trains, chooses parameters, or changes any experiment.
root='E:/2026论文3/outputs/beijing_refinement_20261118';
source=fullfile(root,'paired_chemistry_models');
out=fullfile(root,'result_summary','figures');
protocolPath=fullfile(source,'protocol.json');
assert(isfile(protocolPath),'The actual fixed-configuration protocol must exist.');
p=jsondecode(fileread(protocolPath));
routes=["weather_common","with_O3","with_gases","with_gases_O3"];
names=["共同队列气象","气象 + O_3","气象 + 三气体","气象 + 三气体 + O_3"];
colors=[.18 .29 .38;.08 .40 .65;.04 .51 .39;.74 .21 .18];
tasks=["historical","forward"];cohorts=["paired_PM_O3_115891","paired_PM_O3_82991"];
tables=cell(1,2);gateSHA=cell(1,2);tableSHA=cell(1,2);
for j=1:2
    directory=fullfile(source,'evaluation',char(tasks(j)));
    gatePath=fullfile(directory,'independent_evaluation_complete.json');
    assert(isfile(gatePath),'Both task audits must be complete before plotting.');
    gate=jsondecode(fileread(gatePath));
    assert(strcmp(gate.status,'passed')&&strcmp(gate.task,tasks(j)));
    assert(strcmp(gate.signature,p.signature));
    assert(strcmp(gate.protocol_sha256,fileSHA(protocolPath)));
    assert(strcmp(gate.producer_sha256,p.producer_sha256));
    assert(strcmp(gate.source_sha256,p.source_sha256));
    metricPath=fullfile(directory,'metrics_all_groups.csv');
    intervalPath=fullfile(directory,'paired_gain_CI.csv');
    assert(strcmp(fileSHA(metricPath),gate.outputs_sha256.(matlab.lang.makeValidName('metrics_all_groups.csv'))));
    assert(strcmp(fileSHA(intervalPath),gate.outputs_sha256.(matlab.lang.makeValidName('paired_gain_CI.csv'))));
    t=readData(metricPath);t=t(t.cohort==cohorts(j),:);whole=t(t.scope=="all"&t.group=="all",:);
    assert(height(whole)==4&&all(ismember(routes,whole.route)));
    assert(numel(unique(whole.n))==1&&numel(unique(whole.n_dates))==1&&numel(unique(whole.cohort))==1);
    joint=t(t.scope=="pollution_state"&t.group=="joint_high",:);
    assert(height(joint)==4&&all(ismember(routes,joint.route)));
    assert(numel(unique(joint.n))==1&&numel(unique(joint.n_dates))==1);
    assert(all(isfinite([whole.R2;whole.RMSE;whole.bias;joint.RMSE;joint.bias])));
    tables{j}=t;gateSHA{j}=fileSHA(gatePath);tableSHA{j}=fileSHA(metricPath);
end
if ~isfolder(out),mkdir(out);end
r2=zeros(4,2);rmse=zeros(4,2);bias=zeros(4,2);counts=zeros(2,2);dateCounts=zeros(2,2);
for j=1:2
    t=tables{j};
    for k=1:4
        a=t(t.scope=="all"&t.group=="all"&t.route==routes(k),:);
        b=t(t.scope=="pollution_state"&t.group=="joint_high"&t.route==routes(k),:);
        assert(height(a)==1&&height(b)==1);
        r2(k,j)=a.R2;rmse(k,j)=b.RMSE;bias(k,j)=b.bias;
        counts(:,j)=[a.n;b.n];dateCounts(:,j)=[a.n_dates;b.n_dates];
    end
end
span=max(max(r2,[],'all')-min(r2,[],'all'),.10);
r2lim=[min(0,min(r2,[],'all'))-.05*span,max(r2,[],'all')+.22*span];
rmseLim=[0,max(rmse,[],'all')*1.23];
spanBias=max(max(bias,[],'all')-min(bias,[],'all'),5);
biasLim=[min(0,min(bias,[],'all'))-.10*spanBias,max(0,max(bias,[],'all'))+.23*spanBias];
f=figure('Visible','off','Color','white','Units','centimeters','Position',[1 1 17 15.5],...
    'PaperUnits','centimeters','PaperSize',[17 15.5],'PaperPosition',[0 0 17 15.5],...
    'PaperPositionMode','manual','Renderer','painters','InvertHardcopy','off');
for j=1:2
    if j==1,x=.31;heading='(a) 历史留月块重建';else,x=.68;heading='(b) 逐年向前验证';end
    a=axisStyle(f,[x .65 .27 .25]);hold(a,'on');
    for k=1:4
        plot(a,r2(k,j),k,'o','MarkerSize',4.8,'MarkerFaceColor',colors(k,:),'Color',colors(k,:),'LineWidth',.9);
        text(a,r2(k,j)+.025*diff(r2lim),k,sprintf('%.3f',r2(k,j)),...
            'FontName','Times New Roman','FontSize',7.7,'VerticalAlignment','middle');
    end
    set(a,'XLim',r2lim,'YLim',[.45 4.55],'YDir','reverse','YTick',1:4);
    if j==1,set(a,'YTickLabel',names);else,set(a,'YTickLabel',[]);end
    xlabel(a,'R^2','FontName','Times New Roman','Interpreter','tex');
    title(a,{heading,sprintf('共同队列 n = %s',commas(counts(1,j)))},...
        'FontName','宋体','FontWeight','normal','FontSize',8.7,'Interpreter','tex');

    if j==1,x=.31;letter='c';heading='历史联合高值';else,x=.68;letter='d';heading='向前联合高值';end
    a=axisStyle(f,[x .21 .115 .25]);hold(a,'on');
    b=axisStyle(f,[x+.16 .21 .115 .25]);hold(b,'on');
    for k=1:4
        plot(a,rmse(k,j),k,'o','MarkerSize',4.7,'MarkerFaceColor',colors(k,:),'Color',colors(k,:),'LineWidth',.9);
        plot(b,bias(k,j),k,'o','MarkerSize',4.7,'MarkerFaceColor',colors(k,:),'Color',colors(k,:),'LineWidth',.9);
        text(a,rmse(k,j)+.025*diff(rmseLim),k,sprintf('%.1f',rmse(k,j)),...
            'FontName','Times New Roman','FontSize',7.2,'VerticalAlignment','middle');
        text(b,bias(k,j)+.025*diff(biasLim),k,sprintf('%+.1f',bias(k,j)),...
            'FontName','Times New Roman','FontSize',7.2,'VerticalAlignment','middle');
    end
    xline(b,0,':','Color',[.35 .35 .35],'LineWidth',.65);
    set([a b],'YLim',[.45 4.55],'YDir','reverse','YTick',1:4);
    set(a,'XLim',rmseLim);set(b,'XLim',biasLim,'YTickLabel',[]);
    if j==1,set(a,'YTickLabel',names);else,set(a,'YTickLabel',[]);end
    xlabel(a,{'RMSE','/ (\mu g\cdot m^{-3})'},'FontName','宋体','Interpreter','tex');
    xlabel(b,{'偏差','/ (\mu g\cdot m^{-3})'},'FontName','宋体','Interpreter','tex');
    annotation(f,'textbox',[x .505 .28 .075],'String',...
        {sprintf('(%s) %s',letter,heading),sprintf('n = %s；日期 = %s',commas(counts(2,j)),commas(dateCounts(2,j)))},...
        'FontName','宋体','FontSize',8.7,'HorizontalAlignment','center','EdgeColor','none','Interpreter','none');
end
annotation(f,'textbox',[.10 .025 .86 .095],'String',...
    {'固定A既定参数和轮数；四路线在每个任务使用同一训练及测试站点日。',...
     '联合高值：PM_{2.5} > 75、O_3 MDA8 > 160 \mu g\cdot m^{-3}；偏差为预测减实测。'},...
    'FontName','宋体','FontSize',7.5,'HorizontalAlignment','center','EdgeColor','none','Interpreter','tex');
stem=fullfile(out,'Fig05_固定A配置的污染物条件信息比较');drawnow;
print(f,[stem '.png'],'-dpng','-r600','-painters');print(f,[stem '.pdf'],'-dpdf','-painters');
print(f,[stem '.svg'],'-dsvg','-painters');savefig(f,[stem '.fig']);close(f);
record=struct('status','created_requires_visual_QA','protocol_sha256',fileSHA(protocolPath),...
    'historical_audit_sha256',gateSHA{1},'forward_audit_sha256',gateSHA{2},...
    'historical_metric_sha256',tableSHA{1},'forward_metric_sha256',tableSHA{2},...
    'routes',routes,'information_set_comparison_only',true,'no_parameter_selection',true,...
    'png_sha256',fileSHA([stem '.png']),'pdf_sha256',fileSHA([stem '.pdf']),...
    'svg_sha256',fileSHA([stem '.svg']),'fig_sha256',fileSHA([stem '.fig']));
fid=fopen([stem '_source_bindings.json'],'w','n','UTF-8');assert(fid>=0);fprintf(fid,'%s',jsonencode(record));fclose(fid);
fid=fopen([stem '_图注.txt'],'w','n','UTF-8');assert(fid>=0);
fprintf(fid,'%s\n', ['图5 固定A配置的污染物条件信息对照。历史与逐年向前任务中四路线均使用各自完整PM与O3共同有效队列，逐折沿用A既定超参数、轮数和种子，全部实际重训且不另调参。' ...
    '(a、b)共同队列R²，采用相同横轴范围；(c、d)同一联合高值组的RMSE和预测减实测偏差，两个量分别使用独立点图坐标，无双轴。' ...
    '三气体指同日CO、NO2和SO2。污染物协变量增加的是观测信息，分数不等于气象解释率，也不构成O3对PM2.5的因果效应；联合高值使用既定PM2.5>75和O3 MDA8>160 μg/m³描述分组。']);
fclose(fid);
fprintf('PAIRED_INFORMATION_SCIENTIFIC_FIGURE_CREATED_REQUIRES_VISUAL_REVIEW %s\n',stem);
end

function t=readData(path)
o=detectImportOptions(path,'Encoding','UTF-8');o.VariableNamingRule='preserve';t=readtable(path,o);
for k=1:width(t),if iscell(t.(k)),t.(k)=string(t.(k));end,end
end
function a=axisStyle(f,position)
a=axes(f,'Position',position,'FontName','宋体','FontSize',7.8,'LineWidth',.65,...
    'Box','off','TickDir','out','TickLength',[.018 .018],'Color','white','TickLabelInterpreter','tex');
end
function s=commas(n)
s=regexprep(sprintf('%d',n),'\d(?=(\d{3})+$)','$&,');
end
function h=fileSHA(path)
fid=fopen(path,'rb');assert(fid>=0);bytes=fread(fid,Inf,'*uint8');fclose(fid);
md=java.security.MessageDigest.getInstance('SHA-256');md.update(typecast(bytes,'int8'));
h=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
