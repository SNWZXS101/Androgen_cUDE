function v2_save(f,root,name)
out=getenv('CUDE_PLOT_OUTPUT');if isempty(out),out=fullfile(root,'manuscript','figures');end;if ~exist(out,'dir'),mkdir(out);end
savefig(f,fullfile(out,[name '.fig']));exportgraphics(f,fullfile(out,[name '.png']),'Resolution',450);exportgraphics(f,fullfile(out,[name '.pdf']),'ContentType','vector');close(f);
g=openfig(fullfile(out,[name '.fig']),'invisible'); a=findall(g,'Type','axes');if isempty(a),error('No editable axes: %s',name);end
old=a(1).LineWidth;a(1).LineWidth=old+0.01;a(1).LineWidth=old;tmp=[tempname '.fig'];savefig(g,tmp);close(g);g=openfig(tmp,'invisible');if isempty(findall(g,'Type','axes')),error('Cannot reopen edited %s',name);end;close(g);delete(tmp);
end
