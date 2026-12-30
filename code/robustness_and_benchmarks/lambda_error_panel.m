function lambda_error_panel(root,channel,name)
path=fullfile(root,'results','robustness_and_benchmarks','lambda_sensitivity_summary.csv');
if ~isfile(path),error('No actual sensitivity summary exists: %s',path);end
t=readtable(path,'Delimiter',',','VariableNamingRule','preserve');prefix=[channel '_MAE_'];fields=strcat(prefix,{'median','q1','q3'});need=[{'lambda_A','model','seed','status'} fields];
if ~all(ismember(need,t.Properties.VariableNames)),error('Sensitivity table is missing required fields.');end
t=t(strcmpi(string(t.status),'complete') & strcmpi(string(t.model),'joint') & t.seed==20261105,:);t=sortrows(t,'lambda_A');expected=[.032;.048;.064;.080;.096];
if height(t)~=5 || any(abs(t.lambda_A-expected)>1e-10),error('The five prescribed completed primary-seed runs are required.');end
y=t.(fields{1});lo=t.(fields{2});hi=t.(fields{3});if any(~isfinite([y;lo;hi])) || any(lo>y | y>hi),error('Invalid patient-level error/IQR.');end
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 12 9]);a=axes(f,'Position',[.24 .20 .70 .66]);hold(a,'on');errorbar(a,t.lambda_A,y,y-lo,hi-y,'-o','Color',[0 .447 .698],'LineWidth',2,'MarkerFaceColor',[0 .447 .698],'MarkerSize',6,'CapSize',8);
xlabel(a,'Fixed effective turnover \lambda_A (day^{-1})');if strcmp(channel,'A'),ylabel(a,'Testosterone MAE (nmol/L)');else,ylabel(a,'PSA MAE (ng/mL)');end
title(a,'Patient-level median and IQR');xticks(a,expected);set(a,'FontName','Arial','FontSize',10,'LineWidth',1.1,'Box','off','TickDir','out');save_benchmark_figure(f,root,name);
end
