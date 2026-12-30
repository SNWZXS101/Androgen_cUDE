function lambda_delta_source(root)
% Patient-level medians/IQR, only after all five independent runs complete.
path=fullfile(root,'results','robustness_and_benchmarks','lambda_sensitivity_summary.csv');
if ~isfile(path),error('No actual sensitivity summary exists: %s',path);end
t=readtable(path,'Delimiter',',','VariableNamingRule','preserve');need={'lambda_A','model','seed','status','delta_R_median','delta_R_q1','delta_R_q3','delta_R_negative','delta_R_positive','delta_R_zero'};
if ~all(ismember(need,t.Properties.VariableNames)),error('Sensitivity table is missing required fields.');end
t=t(strcmpi(string(t.status),'complete') & strcmpi(string(t.model),'joint') & t.seed==20261105,:);
t=sortrows(t,'lambda_A');expected=[.032;.048;.064;.080;.096];
if height(t)~=5 || any(abs(t.lambda_A-expected)>1e-10),error('The five prescribed completed primary-seed runs are required.');end
if any(t.delta_R_negative+t.delta_R_positive+t.delta_R_zero~=41),error('Expected all 41 paired patients for each lambda.');end
y=t.delta_R_median;lo=t.delta_R_q1;hi=t.delta_R_q3;
if any(~isfinite([y;lo;hi])) || any(lo>y | y>hi),error('Invalid or missing patient-level median/IQR.');end
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 12 9]);a=axes(f,'Position',[.24 .20 .70 .59]);hold(a,'on');
yline(a,0,'--','Color',[.4 .4 .4]);errorbar(a,t.lambda_A,y,y-lo,hi-y,'-o','Color',[0 .447 .698],'LineWidth',2,'MarkerFaceColor',[0 .447 .698],'MarkerSize',6,'CapSize',8);
xlabel(a,'Effective turnover \lambda_A (day^{-1})');ylabel(a,'\Delta\rho (nmol/L/day)');
title(a,'OFF2 - OFF1: median and IQR (n = 41)','FontSize',9);xticks(a,expected);set(a,'FontName','Arial','FontSize',10,'LineWidth',1.1,'Box','off','TickDir','out');
annotation(f,'rectangle',[.01 .01 .98 .98],'Color','white','LineWidth',.1);
save_benchmark_figure(f,root,'lambda_delta_source');
end
