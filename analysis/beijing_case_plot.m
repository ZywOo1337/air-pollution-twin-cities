function beijing_case_plot
% Genuine hourly diagnostics for two observation-locked single-day cases.
% No hourly model predictions or WRF-Chem results are drawn here.
% Run: addpath('E:/2026论文3/analysis'); beijing_case_plot

root = fileparts(fileparts(mfilename('fullpath')));
caseDir = fullfile(root, 'outputs', 'beijing_analysis_20261116', 'cases');
out = fullfile(caseDir, 'figures');
if ~exist(out, 'dir'), mkdir(out); end
file = fullfile(caseDir, '4个单日窗口_小时演变中位数四分位数_作图数据.csv');
D = readtable(file, 'VariableNamingRule', 'preserve', 'TextType', 'string');
D = D(D.station_group == "all35", :);
ids = ["BEIJING-SINGLEDAY-20230615", "BEIJING-SINGLEDAY-20230904"];
core = [datetime(2023,6,15), datetime(2023,9,4)];
headings = ["2023-06-15 (SUM-C1)", "2023-09-04 (AUT-C1)"];
coverage = ["相对双高全部条件：14/34站", "相对双高全部条件：16/31站"];

% Colour-blind safe, sufficiently dark line colours; pale opaque bands keep
% PDF/SVG vector output reliable and leave the median curves distinct.
C.pm  = [0.000 0.447 0.698];
C.o3  = [0.800 0.380 0.000];
C.temp= [0.765 0.235 0.180];
C.ssr = [0.590 0.410 0.000];
C.blh = [0.290 0.320 0.610];
C.wind= [0.000 0.500 0.390];
set(groot, 'defaultAxesFontName', 'Times New Roman', ...
    'defaultAxesFontSize', 8, 'defaultAxesLineWidth', 0.65, ...
    'defaultTextFontName', 'SimSun', 'defaultTextFontSize', 8.5);
fig = figure('Color', 'w', 'Units', 'centimeters', ...
    'Position', [3 2 17 18.2], 'Renderer', 'painters', 'Visible', 'off');
set(fig, 'PaperUnits', 'centimeters', 'PaperSize', [17 18.2], ...
    'PaperPosition', [0 0 17 18.2], 'InvertHardcopy', 'off');
chosen = ismember(D.event_id, ids);
L.pm = [0 niceUpper(max(D.("PM2.5_P75")(chosen), [], 'omitnan'))];
L.o3 = [0 niceUpper(max(D.O3_P75(chosen), [], 'omitnan'))];
L.temp = [floor(min(D.T2m_C_P25(chosen), [], 'omitnan')/5)*5 ...
          ceil(max(D.T2m_C_P75(chosen), [], 'omitnan')/5)*5];
L.ssr = [0 niceUpper(max(D.SSR_Wm2_P75(chosen), [], 'omitnan'))];
L.blh = [0 niceUpper(max(D.BLH_m_P75(chosen), [], 'omitnan'))];
L.wind = [0 niceUpper(max(D.WS10_scalar_ms_P75(chosen), [], 'omitnan'))];
xpos = [0.105 0.595];
ypos = [0.736 0.525 0.314 0.103];
panelLetters = {'a','b','c','d','e','f','g','h'};

for col = 1:2
    T = D(D.event_id == ids(col), :);
    T = sortrows(T, 'offset_hours_from_core_start');
    assert(height(T) == 96, 'Expected exactly96 genuine hourly endpoints.');
    x = T.offset_hours_from_core_start;
    dates = core(col) + hours([-48 -24 0 24 48]);
    ticklabels = cellstr(string(dates, 'MM-dd'));
    annotation(fig, 'textbox', [xpos(col)-0.01 .944 .33 .027], ...
        'String', headings(col), 'Interpreter', 'none', 'EdgeColor', 'none', ...
        'HorizontalAlignment', 'center', 'FontName', 'Times New Roman', ...
        'FontSize', 9, 'FontWeight', 'normal', 'Margin', 0);
    annotation(fig, 'textbox', [xpos(col)-0.01 .919 .33 .023], ...
        'String', coverage(col), 'Interpreter', 'none', 'EdgeColor', 'none', ...
        'HorizontalAlignment', 'center', 'FontName', 'SimSun', ...
        'FontSize', 8, 'Margin', 0);

    % First two rows are actual hourly concentrations, not daily PM or MDA8.
    ax = axes(fig, 'Position', [xpos(col) ypos(1) .31 .171]);
    baseAxes(ax, L.pm, ticklabels, false);
    [hband,hmed] = plotBand(ax, x, T.("PM2.5_P25"), T.("PM2.5_median"), ...
        T.("PM2.5_P75"), C.pm);
    ylabel(ax, 'PM_{2.5} / (\mu g m^{-3})', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    markPanel(ax, panelLetters{col});
    n = T.("PM2.5_n")(x>0 & x<=24);
    text(ax, .98, .92, sprintf('n = %d–%d', min(n), max(n)), ...
        'Units', 'normalized', 'HorizontalAlignment', 'right', ...
        'FontName', 'Times New Roman', 'FontSize', 7.5, 'Color', [.3 .3 .3]);

    ax = axes(fig, 'Position', [xpos(col) ypos(2) .31 .171]);
    baseAxes(ax, L.o3, ticklabels, false);
    plotBand(ax, x, T.O3_P25, T.O3_median, T.O3_P75, C.o3);
    ylabel(ax, 'O_3 / (\mu g m^{-3})', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    markPanel(ax, panelLetters{2+col});
    n = T.O3_n(x>0 & x<=24);
    text(ax, .98, .92, sprintf('n = %d–%d', min(n), max(n)), ...
        'Units', 'normalized', 'HorizontalAlignment', 'right', ...
        'FontName', 'Times New Roman', 'FontSize', 7.5, 'Color', [.3 .3 .3]);

    ax = axes(fig, 'Position', [xpos(col) ypos(3) .31 .171]);
    yyaxis(ax, 'left');
    baseAxes(ax, L.temp, ticklabels, false);
    plotBand(ax, x, T.T2m_C_P25, T.T2m_C_median, T.T2m_C_P75, C.temp);
    ylabel(ax, 'T / ^{\circ}C', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    ax.YAxis(1).Color = C.temp;
    yyaxis(ax, 'right');
    plot(ax, x, T.SSR_Wm2_median, '-', 'Color', C.ssr, 'LineWidth', .95);
    ylim(ax, L.ssr);
    ylabel(ax, 'SSR / (W m^{-2})', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    ax.YAxis(2).Color = C.ssr;
    set(ax, 'XTickLabel', []);
    yyaxis(ax, 'left');
    markPanel(ax, panelLetters{4+col});

    ax = axes(fig, 'Position', [xpos(col) ypos(4) .31 .171]);
    yyaxis(ax, 'left');
    baseAxes(ax, L.blh, ticklabels, true);
    plotBand(ax, x, T.BLH_m_P25, T.BLH_m_median, T.BLH_m_P75, C.blh);
    ylabel(ax, 'BLH / m', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    ax.YAxis(1).Color = C.blh;
    yyaxis(ax, 'right');
    plot(ax, x, T.WS10_scalar_ms_median, '-', 'Color', C.wind, 'LineWidth', .95);
    ylim(ax, L.wind);
    ylabel(ax, 'WS / (m s^{-1})', 'FontName', 'Times New Roman', 'FontSize', 8.5, 'Interpreter', 'tex');
    ax.YAxis(2).Color = C.wind;
    yyaxis(ax, 'left');
    xlabel(ax, '北京时间 / 月-日', 'FontName', 'SimSun', 'FontSize', 8.5);
    markPanel(ax, panelLetters{6+col});
end
drawnow;
base = fullfile(out, '北京两个单日候选_真实小时污染与气象');
exportgraphics(fig, [base '.png'], 'Resolution', 600, 'BackgroundColor', 'white');
exportgraphics(fig, [base '.pdf'], 'ContentType', 'vector', 'BackgroundColor', 'white');
print(fig, [base '.svg'], '-dsvg', '-painters');
savefig(fig, [base '.fig']);
close(fig);
fprintf('Beijing single-day case figure written: %s\n', base);
end

function baseAxes(ax, yl, ticklabels, showX)
hold(ax, 'on');
xlim(ax, [-48 48]); ylim(ax, yl);
set(ax, 'Box', 'off', 'TickDir', 'out', 'TickLength', [.017 .017], ...
    'XTick', [-48 -24 0 24 48], 'FontSize', 8, 'Layer', 'top', ...
    'XColor', [.1 .1 .1], 'YColor', [.1 .1 .1], 'XGrid', 'off', 'YGrid', 'off');
patch(ax, [0 24 24 0], [yl(1) yl(1) yl(2) yl(2)], [.94 .94 .94], ...
    'EdgeColor', 'none', 'HandleVisibility', 'off');
plot(ax, [0 0], yl, ':', 'Color', [.67 .67 .67], 'LineWidth', .6, 'HandleVisibility', 'off');
plot(ax, [24 24], yl, ':', 'Color', [.67 .67 .67], 'LineWidth', .6, 'HandleVisibility', 'off');
if showX
    set(ax, 'XTickLabel', ticklabels);
else
    set(ax, 'XTickLabel', []);
end
end

function [band,med] = plotBand(ax, x, p25, central, p75, colour)
valid = isfinite(x) & isfinite(p25) & isfinite(central) & isfinite(p75);
% Separate contiguous valid runs so bands never interpolate over missing data.
edges = diff([false; valid; false]);
starts = find(edges == 1); stops = find(edges == -1)-1;
band = gobjects(1);
for k = 1:numel(starts)
    ix = starts(k):stops(k);
    h = fill(ax, [x(ix); flipud(x(ix))], [p25(ix); flipud(p75(ix))], ...
        .82 + .18*colour, 'EdgeColor', 'none');
    if k == 1, band = h; else, set(h, 'HandleVisibility', 'off'); end
end
med = plot(ax, x, central, '-', 'Color', colour, 'LineWidth', 1.05);
end

function markPanel(ax, letter)
text(ax, .018, .95, ['(' letter ')'], 'Units', 'normalized', ...
    'VerticalAlignment', 'top', 'FontName', 'Times New Roman', 'FontSize', 9);
end

function upper = niceUpper(v)
if ~isfinite(v) || v <= 0, upper = 1; return; end
scale = 10^floor(log10(v));
upper = ceil(v/scale*2)/2*scale;
end
