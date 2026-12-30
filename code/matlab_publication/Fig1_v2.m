function Fig1_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 19]);tl=tiledlayout(f,4,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);v2_panel(root,'Fig1a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1d',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(d)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1e',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(e)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1f',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(f)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1g',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(g)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig1h',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(h)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
v2_save(f,root,'Fig1');
end
