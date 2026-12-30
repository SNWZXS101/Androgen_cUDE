function save_benchmark_figure(f,root,name)
out=fullfile(root,'figures','robustness_and_benchmarks');if ~exist(out,'dir'),mkdir(out);end
savefig(f,fullfile(out,[name '.fig']));exportgraphics(f,fullfile(out,[name '.png']),'Resolution',450);exportgraphics(f,fullfile(out,[name '.pdf']),'ContentType','vector');close(f);
g=openfig(fullfile(out,[name '.fig']),'invisible');a=findall(g,'Type','axes');if isempty(a),error('No axes in %s',name);end
w=a(1).LineWidth;a(1).LineWidth=w+.1;tmp=[tempname '.fig'];savefig(g,tmp);close(g);g=openfig(tmp,'invisible');a=findall(g,'Type','axes');if isempty(a)||abs(a(1).LineWidth-(w+.1))>1e-8,error('Edit/reopen failed %s',name);end;close(g);delete(tmp);
end
