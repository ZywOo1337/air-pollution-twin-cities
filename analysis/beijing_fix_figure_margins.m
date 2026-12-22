function beijing_fix_figure_margins(pattern)
% Preserve the full nominal paper canvas rather than automatic tight PNG crops.
root='E:/2026论文3/outputs/beijing_analysis_20261116/figures';
if nargin<1,pattern='*.fig';end
files=dir(fullfile(root,pattern));
for k=1:numel(files)
    f=openfig(fullfile(files(k).folder,files(k).name),'invisible');
    bars=findobj(f,'Type','ColorBar');
    for b=bars'
        if b.Position(4)>b.Position(3)
            labelX=min(4.5,(.96-b.Position(1))/b.Position(3));
            b.Label.Units='normalized';b.Label.Position=[labelX .5 0];b.Label.FontSize=8;
        end
    end
    [~,stem]=fileparts(files(k).name);base=fullfile(root,stem);
    print(f,[base '.png'],'-dpng','-r600','-painters');
    if ~isempty(bars)
        print(f,[base '.pdf'],'-dpdf','-painters');
        print(f,[base '.svg'],'-dsvg');savefig(f,[base '.fig']);
    end
    close(f);
end
end
