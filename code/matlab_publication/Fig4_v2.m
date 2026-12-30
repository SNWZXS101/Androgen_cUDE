function Fig4_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 15]);tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);v2_panel(root,'Fig4a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig4b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl,[1 2]);v2_panel(root,'Fig4c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
tab=readtable(fullfile(root,'results','androgen_contribution_decomposition.csv'));
v=tab.delta_A180;
text(ax,.98,.94,sprintf('Lower %d    Higher %d',sum(v<0),sum(v>0)), ...
    'Units','normalized','HorizontalAlignment','right','VerticalAlignment','top','FontSize',9);
v2_save(f,root,'Fig4');
end
