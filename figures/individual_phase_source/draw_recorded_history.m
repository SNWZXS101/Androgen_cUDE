function draw_recorded_history
here=fileparts(mfilename('fullpath')); root=fileparts(fileparts(here));
P=readtable(fullfile(root,'results','individual_phase_source','paired_off_features.csv'));
assert(height(P)==41 && numel(unique(P.patient_id))==41);
f=figure('Color','w','Position',[80 80 1250 1050]); tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
x={P.delta_recorded_ON_days_prior,P.delta_C_at_start}; y={P.delta_late_approx,P.delta_increase_approx};
xl={'Additional recorded ON days','Change in filtered C (days)'}; yl={'Change in late source (nmol/L/day)','Change in recovery increment (nmol/L/day)'};
for row=1:2
 for col=1:2
    a=nexttile(tl); scatter(a,x{col},y{row},38,[.18 .43 .55],'filled','MarkerFaceAlpha',.75); hold(a,'on'); yline(a,0,':','Color',[.55 .55 .55]);
    xlabel(a,xl{col}); ylabel(a,yl{row}); title(a,sprintf('(%s) n = 41',char('a'+(row-1)*2+col-1)));
    set(a,'FontName','Arial','FontSize',13,'TickDir','out','Box','off','LineWidth',.8); grid(a,'on'); a.GridAlpha=.12;
 end
end
base=fullfile(here,'recorded_history_association'); savefig(f,[base '.fig']); exportgraphics(f,[base '.png'],'Resolution',200); exportgraphics(f,[base '.pdf'],'ContentType','vector');
g=openfig([base '.fig'],'invisible'); a=findall(g,'Type','axes'); assert(numel(a)==4); set(a(1),'LineWidth',1); tmp=[base '_verify.fig']; savefig(g,tmp); close(g);
g=openfig(tmp,'invisible'); assert(numel(findall(g,'Type','axes'))==4); close(g); delete(tmp); close(f);
end
