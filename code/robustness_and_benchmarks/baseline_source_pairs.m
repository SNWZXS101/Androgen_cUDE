function baseline_source_pairs(root)
% Original 2000-update reference; one pair per patient, no re-estimation.
t=readtable(fullfile(root,'results','robustness_and_benchmarks','formal_baseline_patient.csv'));
t=t(~isnan(t.R1_180)&~isnan(t.R2_180),:);assert(height(t)==41);
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 11 9]);a=axes(f);hold(a,'on');
for k=1:height(t),plot(a,[1 2],[t.R1_180(k) t.R2_180(k)],'-','Color',[.70 .73 .75],'LineWidth',.9);end
scatter(a,ones(height(t),1),t.R1_180,30,[0 .447 .698],'filled');scatter(a,2*ones(height(t),1),t.R2_180,30,[.835 .369 0],'filled');
set(a,'FontName','Arial','FontSize',11,'Box','off','TickDir','out','LineWidth',1.2,'XTick',[1 2],'XTickLabel',{'First OFF','Second OFF'});xlim(a,[.7 2.3]);ylabel(a,'Mean effective source (nmol/L/day)');title(a,'Observed OFF windows: 41 paired patients');
save_benchmark_figure(f,root,'baseline_source_pairs');
end
