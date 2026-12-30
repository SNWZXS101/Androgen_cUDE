function heldout_error_panel(root,channel,name)
% Patient-level held-out errors; A-only is intentionally omitted for PSA.
path=fullfile(root,'results','robustness_and_benchmarks','heldout_summary.csv');
if ~isfile(path),error('No completed held-out summary exists: %s',path);end
t=readtable(path,'Delimiter',',','VariableNamingRule','preserve');need={'model','channel','n_patients','n_observations','MAE_median','MAE_q1','MAE_q3'};
if ~all(ismember(need,t.Properties.VariableNames)),error('Held-out summary is missing required fields.');end
if strcmp(channel,'A'),models={'joint','a_only','simple'};labels={'Joint','A only','Linear'};else,models={'joint','simple'};labels={'Joint','Linear'};end
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 12 9]);a=axes(f);hold(a,'on');counts=zeros(1,numel(models));
for k=1:numel(models)
  z=t(strcmp(string(t.model),models{k}) & strcmp(string(t.channel),channel),:);
  if height(z)~=1 || z.n_patients<=0 || z.n_observations<=0 || ~all(isfinite([z.MAE_median z.MAE_q1 z.MAE_q3])) || z.MAE_q1>z.MAE_median || z.MAE_q3<z.MAE_median
    close(f);error('Missing or invalid true held-out metrics for %s / %s',models{k},channel);
  end
  counts(k)=z.n_patients;
  errorbar(a,k,z.MAE_median,z.MAE_median-z.MAE_q1,z.MAE_q3-z.MAE_median,'o','Color',[0 .447 .698],'LineWidth',2,'MarkerFaceColor',[0 .447 .698],'MarkerSize',7,'CapSize',8);
end
xlim(a,[.5 numel(models)+.5]);xticks(a,1:numel(models));xticklabels(a,labels);
if strcmp(channel,'A'),ylabel(a,'Held-out testosterone MAE (nmol/L)');else,ylabel(a,'Held-out PSA MAE (ng/mL)');end
if any(counts~=counts(1)),close(f);error('Patient counts differ across models; inspect the cohort before plotting.');end
title(a,sprintf('Patient median and IQR (n = %d)',counts(1)));set(a,'FontName','Arial','FontSize',10,'LineWidth',1.1,'Box','off','TickDir','out');
save_benchmark_figure(f,root,name);
end
