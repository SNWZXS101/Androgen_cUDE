function baseline_testosterone_pairs(root)
% Observed 150-180-day values; 18 patients nested in the 41-patient set.
t=readtable(fullfile(root,'results','robustness_and_benchmarks','formal_baseline_patient.csv'));
t=t(~isnan(t.A1_150_180)&~isnan(t.A2_150_180),:);assert(height(t)==18);
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 11 9]);a=axes(f);hold(a,'on');
for k=1:height(t),plot(a,[1 2],[t.A1_150_180(k) t.A2_150_180(k)],'-','Color',[.70 .73 .75],'LineWidth',.9);end
scatter(a,ones(height(t),1),t.A1_150_180,30,[0 .447 .698],'filled');scatter(a,2*ones(height(t),1),t.A2_150_180,30,[.835 .369 0],'filled');
set(a,'FontName','Arial','FontSize',11,'Box','off','TickDir','out','LineWidth',1.2,'XTick',[1 2],'XTickLabel',{'First OFF','Second OFF'});xlim(a,[.7 2.3]);ylabel(a,'Observed testosterone (nmol/L)');title(a,'Days 150–180: 18 paired patients');
save_benchmark_figure(f,root,'baseline_testosterone_pairs');
end
