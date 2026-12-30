function FigS3_v2(root)
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 7]);tl=tiledlayout(f,1,3,'TileSpacing','compact','Padding','compact');
ax=nexttile(tl);publication_panel(root,'FigS3a',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(a)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);publication_panel(root,'FigS3b',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(b)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
ax=nexttile(tl);publication_panel(root,'FigS3c',ax);set(ax,'FontSize',10);text(ax,.02,.98,'(c)','Units','normalized','VerticalAlignment','top','FontWeight','bold','FontSize',12);
v2_save(f,root,'FigS3');
end
