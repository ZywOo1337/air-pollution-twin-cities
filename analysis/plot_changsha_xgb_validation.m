function plot_changsha_xgb_validation(model)
% Plot a selected Changsha model on the fixed time holdout.
arguments
    model (1,1) string {mustBeMember(model,["original","optimized","refined","high_tail", ...
        "accuracy","balanced","peak","catboost","regional_catboost","daily_dynamics", ...
        "decline_correction","catboost_upper_guarded","structure_overall","structure_guarded", ...
        "complementary_blend","adaptive_weights"])} = "original"
end
root=fileparts(fileparts(mfilename('fullpath')));
outputRoot=fullfile(root,'outputs');
destination=fullfile(root,'00_论文工作台','03_实验结果','01_长沙','04_扩散与PM四情景');
optimized=model~="original";
if model=="adaptive_weights"
    folder=fullfile(destination,'模型优化','第八轮优化');
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','eighth_round','matched_predictions.csv');
    forecastColumn=char(model);
    note='CatBoost 集成 · 回落风险修正';
    file=fullfile(folder,'长沙第八轮_回落风险修正_实测预测与四情景误差');
    scores=readtable(fullfile(folder,'第八轮_统一验证表.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
elseif model=="catboost_upper_guarded" || startsWith(model,"structure_") || model=="complementary_blend"
    folder=fullfile(destination,'模型优化','第七轮优化');
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','seventh_round','matched_predictions.csv');
    forecastColumn=char(model);
    if model=="catboost_upper_guarded"
        note='CatBoost 分位修正 · 高浓度';
        file=fullfile(folder,'长沙第七轮_高浓度分位修正_实测预测与四情景误差');
    elseif model=="complementary_blend"
        note='CatBoost 集成 · 结构与高值修正';
        file=fullfile(folder,'长沙第七轮_组合模型_实测预测与四情景误差');
    else
        note='CatBoost 结构优化';
        file=fullfile(folder,"长沙第七轮_CatBoost结构优化_"+model+"_实测预测与四情景误差");
    end
    scores=readtable(fullfile(folder,'第七轮_统一验证表.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
elseif model=="decline_correction"
    folder=fullfile(destination,'模型优化','第六轮优化');
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','sixth_round','matched_predictions.csv');
    forecastColumn=char(model);
    note='CatBoost 集成 · 高位回落修正';
    file=fullfile(folder,'长沙第六轮_高位回落修正_实测预测与四情景误差');
    scores=readtable(fullfile(folder,'第六轮_统一验证表.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
elseif model=="regional_catboost" || model=="daily_dynamics"
    folder=fullfile(destination,'模型优化','第五轮优化');
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','fifth_round','matched_predictions.csv');
    forecastColumn=char(model);
    if model=="regional_catboost"
        note='CatBoost 集成 · 区域气体变化';
        figureName='长沙第五轮_区域气体变化_实测预测与四情景误差';
    else
        note='CatBoost 与 XGBoost · 日际变化修正';
        figureName='长沙第五轮_日际变化修正_实测预测与四情景误差';
    end
    file=fullfile(folder,figureName);
    scores=readtable(fullfile(folder,'第五轮_统一验证表.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
elseif model=="peak" || model=="catboost"
    folder=fullfile(destination,'模型优化','第四轮优化');
    if model=="peak"
        forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','fourth_round','逐站日预测.csv');
        forecastColumn='peak';
        figureName='长沙第四轮_XGBoost峰值优化_实测预测与四情景误差';
        note='岭回归 + XGBoost · 高浓度优先';
    else
        forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','fourth_round_catboost','extended','predictions.csv');
        forecastColumn='catboost_best_standalone';
        figureName='长沙第四轮_CatBoost对照_实测预测与四情景误差';
        note='岭回归 + CatBoost · 独立对照';
    end
    file=fullfile(folder,figureName);
    scores=readtable(fullfile(folder,'第四轮_统一对照.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==string(forecastColumn));
elseif model=="accuracy" || model=="balanced"
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','third_round','逐站日预测.csv');
    forecastColumn=char(model);
    folder=fullfile(destination,'模型优化','第三轮优化');
    scores=readtable(fullfile(folder,'第三轮_同样本验证.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
    if model=="balanced"
        note='岭回归 + XGBoost · 兼顾低浓度';
        file=fullfile(folder,'长沙第三轮_兼顾低浓度_实测预测与四情景误差');
    else
        note='岭回归 + XGBoost · 整体误差优先';
        file=fullfile(folder,'长沙第三轮_整体误差优先_实测预测与四情景误差');
    end
elseif model=="refined" || model=="high_tail"
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','second_round','逐站日预测.csv');
    forecastColumn=char(model);
    folder=fullfile(destination,'模型优化','第二轮优化');
    scores=readtable(fullfile(folder,'第二轮_同样本验证及配对区间.csv'),'Encoding','UTF-8','TextType','string');
    expectedR2=scores.R2(scores.scope=="全部" & scores.model==model);
    if model=="refined"
        note='第二轮优化';
        file=fullfile(folder,'长沙XGBoost_第二轮实测预测与四情景误差');
    else
        note='岭回归 + XGBoost · 高浓度优先';
        file=fullfile(folder,'长沙岭回归-XGBoost_高浓度优先实测预测与四情景误差');
    end
elseif optimized
    forecast=fullfile(outputRoot,'changsha_xgb_optimization_fixed_holdout','污染背景参照_逐站日预测.csv');
    forecastColumn='pollution_memory';
    expectedR2=.7110919971;
    note='加入前期污染观测';
    file=fullfile(destination,'模型优化','长沙XGBoost_优化模型实测预测与四情景误差');
else
    forecast=fullfile(outputRoot,'changsha_pm25_ozone_model_20261106','测试集逐站逐日预测.csv');
    forecastColumn='pred_weather_o3';
    expectedR2=.5255295756;
    file=fullfile(destination,'先筛因子再检验交点','长沙统一XGBoost_留出验证效果');
end
groups=fullfile(outputRoot,'changsha_four_states_20261120','全部站点日四情景.csv');
p=readtable(forecast,'Encoding','UTF-8','TextType','string');
g=readtable(groups,'Encoding','UTF-8','TextType','string');
[found,ii]=ismember(p.source_excel_row,g.source_excel_row);
assert(height(p)==7304 && all(found) && isequal(p.CPM,g.CPM(ii)) && ...
    isequal(p.Site,g.Site(ii)) && isequal(p.Date,g.Date(ii)));
actual=p.CPM;
estimate=p.(forecastColumn);
state=g.state(ii);
assert(isequal(accumarray(state,1),[742;3097;1353;2112]));
assert(all(isfinite(estimate)) && height(unique(p(:,{'Site','Date'})))==7304);
if optimized
    assert(isequal(p.state,state));
end
error=estimate-actual;
r2=1-sum(error.^2)/sum((actual-mean(actual)).^2);
mae=mean(abs(error));
rmse=sqrt(mean(error.^2));
assert(abs(r2-expectedR2)<1e-8);
fprintf('Holdout n = %d, R2 = %.6f, MAE = %.6f, RMSE = %.6f\n',numel(actual),r2,mae,rmse);

font='宋体';
navy=[.04 .32 .53];
ochre=[.70 .29 .12];
grey=[.31 .34 .37];
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 19.2 10.25]);
left=axes(f,'Position',[.098 .18 .360 .685],'FontName','Times New Roman','FontSize',9, ...
    'LineWidth',.6,'Box','off','TickDir','out','TickLength',[.012 .012],'Layer','top');
hold(left,'on');
scaled=@(x) sign(x).*sqrt(abs(x));
scatter(left,scaled(actual),scaled(estimate),6.3,navy,'filled','MarkerEdgeColor','none','MarkerFaceAlpha',.15);
ticks=[0 10 25 50 100 200 400];
values=scaled([actual; estimate]);
range=[min(-.38,min(values)-.3) max(20.48,max(values)+.4)];
diagonal=[min(0,min(values)) max(20,max(values))];
plot(left,diagonal,diagonal,'--','Color',grey,'LineWidth',.90);
set(left,'XLim',range,'YLim',range,'XTick',scaled(ticks),'YTick',scaled(ticks), ...
    'XTickLabel',string(ticks),'YTickLabel',string(ticks),'DataAspectRatio',[1 1 1]);
xlabel(left,'实测 PM_{2.5} / 原表尺度','FontName',font,'FontSize',9.5);
ylabel(left,'预测 PM_{2.5} / 原表尺度','FontName',font,'FontSize',9.5);
if optimized
    title(left,'(a)  优化模型的实测值与预测值','FontName',font,'FontSize',10.3,'FontWeight','normal');
    text(left,.95,20.05,note,'FontName',font,'FontSize',8.4,'Color',navy);
    text(left,.5,-.21,'双轴采用平方根间距，刻度标示原值', ...
        'Units','normalized','HorizontalAlignment','center','FontName',font, ...
        'FontSize',7.5,'Color',grey,'Clipping','off');
else
    title(left,'(a)  验证期实测值与预测值','FontName',font,'FontSize',10.3,'FontWeight','normal');
end
text(left,.95,19.25,sprintf('R^{2} = %.3f\nMAE = %.2f\nRMSE = %.2f',r2,mae,rmse), ...
    'FontName','Times New Roman','FontSize',9.2,'VerticalAlignment','top','Color',[.14 .14 .14]);
text(left,15.1,17.35,'1:1 线','FontName',font,'FontSize',8.5,'Color',grey,'Rotation',45);

right=axes(f,'Position',[.644 .18 .323 .685],'FontName','Times New Roman','FontSize',9, ...
    'LineWidth',.65,'Box','off','TickDir','out','TickLength',[.012 .012],'Layer','top');
hold(right,'on');
xline(right,0,'--','Color',grey,'LineWidth',.78);
labels=["扩散较好、PM_{2.5}偏高";"扩散较好、PM_{2.5}偏低"; ...
        "扩散较差、PM_{2.5}偏高";"扩散较差、PM_{2.5}偏低"];
colors=[ochre;navy;ochre;navy];
for k=1:4
    e=error(state==k);
    y=5-k;
    q=quantile(e,[.05,.25,.5,.75,.95]);
    mu=mean(e);
    assert(q(1)>=-70 && q(5)<=61);
    fprintf('State %d: n = %d, p05 = %.3f, p95 = %.3f, bias = %+.3f\n',k,numel(e),q(1),q(5),mu);
    c=colors(k,:);
    plot(right,q([1 5]),[y y],'-','Color',grey,'LineWidth',.7);
    for t=q([1 5])
        plot(right,[t t],y+[-.082 .082],'-','Color',grey,'LineWidth',.7);
    end
    patch(right,q([2 4 4 2]),y+[-.155 -.155 .155 .155],.80+.20*c, ...
        'EdgeColor',c,'LineWidth',.7);
    plot(right,q(3)*[1 1],y+[-.155 .155],'-','Color',c,'LineWidth',1.05);
    plot(right,mu,y,'d','Color',c,'MarkerFaceColor',c,'MarkerSize',5.3);
    text(right,-73.2,y,labels(k),'HorizontalAlignment','right','VerticalAlignment','middle', ...
        'FontName',font,'FontSize',8.6,'Clipping','off');
    text(right,50.5,y,sprintf('%+.1f',mu),'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'FontName','Times New Roman','FontSize',9,'Color',c);
end
text(right,50.5,4.48,'平均偏差','HorizontalAlignment','center','FontName',font,'FontSize',8.1);
set(right,'XLim',[-70 61],'YLim',[.47 4.73],'XTick',-60:20:60,'YTick',[]);
xlabel(right,'预测误差（预测值减实测值）/ 原表尺度','FontName',font,'FontSize',9.4);
title(right,'(b)  同一模型在四种情景中的误差分布','FontName',font,'FontSize',10.3,'FontWeight','normal');
key1=plot(right,nan,nan,'s','Color',grey,'MarkerFaceColor',[.88 .89 .9],'MarkerSize',6);
key2=plot(right,nan,nan,'-','Color',grey,'LineWidth',.8);
key3=plot(right,nan,nan,'kd','MarkerFaceColor',grey,'MarkerSize',4.5);
L=legend(right,[key1 key2 key3],{'中间 50%','第 5～95 百分位','均值'}, ...
    'Orientation','horizontal','FontName',font,'FontSize',8.45,'Box','off','Units','normalized');
pos=L.Position;
L.Position=[.73-pos(3)/2 .928 pos(3) pos(4)];
exportgraphics(f,[file '.png'],'Resolution',600);
exportgraphics(f,[file '.pdf'],'ContentType','vector');
savefig(f,[file '.fig']);
close(f);
end
