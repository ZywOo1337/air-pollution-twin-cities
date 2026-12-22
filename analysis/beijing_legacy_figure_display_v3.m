function beijing_legacy_figure_display_v3
% Reprint immutable existing native figures; only radar-label clearance changes.
% No numerical plot data, clustering labels or observational summaries change.
root='E:/2026论文3/outputs';out=fullfile(root,'beijing_optimization_20261117','legacy_figures_verified');
if ~isfolder(out),mkdir(out);end
paths={fullfile(root,'beijing_analysis_20261116','clustering','figures','Fig01_北京分季气象聚类雷达图.fig'),...
    fullfile(root,'beijing_analysis_20261116','clustering','figures','Fig02_北京气象类别占比与分布.fig'),...
    fullfile(root,'beijing_analysis_20261116','cases','fixed_threshold_supplement','figures',...
        '北京固定阈值联合高值单日_20150712真实小时演变.fig')};
for k=1:numel(paths)
    assert(isfile(paths{k}));f=openfig(paths{k},'new','invisible');
    if k==1
        count=0;
        for h=findall(f,'Type','text')'
            if any(contains(string(h.String),"风速中位数"))
                pos=h.Position;pos(2)=1.28;h.Position=pos;count=count+1;
            end
        end
        assert(count==4,'Expected exactly four radar north-label blocks.');
    end
    f.Units='centimeters';f.PaperUnits='centimeters';dimensions=f.PaperSize;
    f.Position=[2 2 17 dimensions(2)];f.PaperSize=[17 dimensions(2)];
    f.PaperPosition=[0 0 17 dimensions(2)];f.PaperPositionMode='manual';f.Renderer='painters';f.InvertHardcopy='off';
    [~,name]=fileparts(paths{k});stem=fullfile(out,name);drawnow;
    print(f,[stem '.png'],'-dpng','-r600','-painters');
    print(f,[stem '.pdf'],'-dpdf','-painters');print(f,[stem '.svg'],'-dsvg','-painters');
    savefig(f,[stem '.fig']);close(f);
    fprintf('LEGACY_NATIVE_PAPER_COPY %s\n',name);
end
fid=fopen(fullfile(out,'display_changes.txt'),'w','n','UTF-8');
fprintf(fid,'%s\n','仅将4个雷达图北向标题块上移，消除归一化刻度1与风速单位的交叠。',...
    '三个图均从旧原生FIG载入并按固定170mm纸张另存四格式；旧成品与所有数值数据未改。');fclose(fid);
end
