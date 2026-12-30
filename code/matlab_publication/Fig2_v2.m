function Fig2_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 15]);tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);v2_panel(root,'Fig2a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig2b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig2c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'Fig2d',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(d)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
v2_save(f,root,'Fig2');
end
