function publication_panel(root, name, ax)
% All inputs are the existing patient-level CSVs and unchanged neural model.
addpath(fullfile(root,'code','matlab_revision'),'-end');
addpath(fullfile(root,'code','matlab_primary'),'-end');
if startsWith(name,'Fig2')
    phase_panel(root,name(end),ax);
elseif startsWith(name,'Fig3')
    codes=struct('a','Fig4b','b','Fig4c','c','Fig4d');
    primary_panel(root,codes.(name(end)),ax);
    if name(end)=='a', text(ax,.98,.97,'n = 41','Units','normalized','HorizontalAlignment','right','VerticalAlignment','top','FontSize',8); end
    if name(end)=='b', text(ax,.98,.97,'n = 18','Units','normalized','HorizontalAlignment','right','VerticalAlignment','top','FontSize',8); end
    if name(end)=='c', text(ax,.98,.06,'n = 18; R^2 = 0.298','Units','normalized','HorizontalAlignment','right','VerticalAlignment','bottom','FontSize',7); end
elseif startsWith(name,'Fig4')
    codes=struct('a','Fig5a','b','Fig5b','c','Fig5c');
    primary_panel(root,codes.(name(end)),ax);
    if name(end)=='a' || name(end)=='b'
        legend(ax,'off');
    else
        xticklabels(ax,{'Earlier','Later'});xtickangle(ax,0);
    end
elseif startsWith(name,'FigS3')
    if name(end)=='a'
        primary_panel(root,'Fig4a',ax);
        legend(ax,'off');
        t=findall(ax,'Type','text','String','n=66');if ~isempty(t),t(1).Position(1)=1.35;end
    elseif name(end)=='c'
        primary_panel(root,'Fig5d',ax);
        xtickangle(ax,0);xlim(ax,[.5 3.5]);
    else
        t=readtable(fullfile(root,'results','figure_data','Fig4e.csv'),'TextType','string');hold(ax,'on');box(ax,'off');
        set(ax,'FontName','Arial','FontSize',8,'LineWidth',.7,'TickDir','out');
        for phase=["first","second"]
            v=t(string(t.series)==phase,:);col=[0 .447 .698];offset=-3;
            if phase=="second",col=[.835 .369 0];offset=3;end
            errorbar(ax,v.x+offset,v.y,v.y-v.low,v.high-v.y,'o','Color',col,'MarkerFaceColor','w','LineStyle','none','MarkerSize',3,'LineWidth',.7,'DisplayName',char(phase));
            for j=1:height(v),text(ax,v.x(j)+offset,v.high(j),sprintf(' %d',v.n(j)),'FontSize',5,'Color',col,'VerticalAlignment','bottom');end
        end
        xlabel(ax,'Days after OFF');ylabel(ax,'Observed testosterone (nmol/L)');xlim(ax,[0 180]);
    end
end
end
