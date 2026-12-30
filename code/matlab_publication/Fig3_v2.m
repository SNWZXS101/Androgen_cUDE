function Fig3_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 15]);tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);v2_panel(root,'Fig3a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig3b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig3c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig3d',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(d)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
v2_save(f,root,'Fig3');
end
