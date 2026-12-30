function FigS2_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 19]);tl=tiledlayout(f,3,2,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);v2_panel(root,'FigS2a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'FigS2b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'FigS2c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'FigS2d',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(d)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'FigS2e',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(e)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);v2_panel(root,'FigS2f',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(f)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
v2_save(f,root,'FigS2');
end
