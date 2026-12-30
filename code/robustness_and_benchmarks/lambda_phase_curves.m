function lambda_phase_curves(root,phase,name)
% Actual patient-balanced 180-day means from completed independent integrations.
summary=fullfile(root,'results','robustness_and_benchmarks','lambda_sensitivity_summary.csv');
if ~isfile(summary),error('Sensitivity summary missing');end
t=readtable(summary,'Delimiter',',','VariableNamingRule','preserve');need={'lambda_A','model','seed','status','checkpoint'};
if ~all(ismember(need,t.Properties.VariableNames)),error('Sensitivity summary fields missing');end
t=t(strcmpi(string(t.status),'complete') & strcmpi(string(t.model),'joint') & t.seed==20261105,:);t=sortrows(t,'lambda_A');expected=[.032;.048;.064;.080;.096];
if height(t)~=5 || any(abs(t.lambda_A-expected)>1e-10),error('Five completed primary-seed models are required.');end
curves=cell(5,1);for k=1:5
  [~,base,~]=fileparts(char(string(t.checkpoint(k))));base=regexprep(base,'_best$','');
  source=fullfile(root,'results','robustness_and_benchmarks',base,'population_phase_curves.csv');
  if ~isfile(source),error('Real independent phase trajectory missing: %s',source);end
  c=readtable(source,'Delimiter',',','VariableNamingRule','preserve');c=c(strcmpi(string(c.phase),phase),:);c=sortrows(c,'elapsed_day');
  expected_n=63;if strcmpi(phase,'OFF'),expected_n=64;end
  if height(c)~=181 || any(c.elapsed_day~=(0:180)') || any(c.count~=expected_n) || any(~isfinite(c.mean)),error('Invalid %s patient-balanced phase series: %s',phase,source);end
  curves{k}=c;
end
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 13 9]);a=axes(f,'Position',[.22 .20 .72 .66]);hold(a,'on');colors=[.00 .45 .70;.00 .60 .50;.35 .35 .35;.80 .47 .20;.74 .30 .35];styles={'-','--','-',':','-.'};
for k=1:5,c=curves{k};plot(a,c.elapsed_day,c.mean,'Color',colors(k,:),'LineStyle',styles{k},'LineWidth',2,'DisplayName',sprintf('%.3f day^{-1}',t.lambda_A(k)));end
xlim(a,[0 180]);xlabel(a,['Days since recorded ' phase ' switch']);ylabel(a,'Mean effective source (nmol/L/day)');title(a,[phase ': patient-weighted neural means']);legend(a,'Location','best','Box','off');set(a,'FontName','Arial','FontSize',10,'LineWidth',1.1,'Box','off','TickDir','out');
if strcmpi(phase,'ON')
  inset=axes(f,'Position',[.32 .44 .29 .30]);hold(inset,'on');
  for k=1:5,c=curves{k};idx=c.elapsed_day<=7;plot(inset,c.elapsed_day(idx),c.mean(idx),'Color',colors(k,:),'LineStyle',styles{k},'LineWidth',1.3);end
  xlim(inset,[0 7]);title(inset,'First 7 days','FontSize',8);set(inset,'FontName','Arial','FontSize',8,'Box','on','LineWidth',.8,'TickDir','out');
end
save_benchmark_figure(f,root,name);
end
