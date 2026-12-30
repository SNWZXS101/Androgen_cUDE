function Fig5_repeated_off_20261117(root)
% Panel e uses paired source estimates for 41 participants.
addpath(fullfile(root,'code','matlab_publication')); out=fullfile(root,'manuscript','figures');
t=readtable(fullfile(root,'results','recovery_feature_revision','recovery_features_patient.csv'),'TextType','string');t=t(t.model=="formal",:);
assert(height(t)==41 && numel(unique(t.patient_id))==41);
x=t.delta_start;y=t.delta_late;flag=x>=0 & y<0; down=y<x;
assert(sum(flag)==23 && sum(down)==35);
paired=readtable(fullfile(root,'results','matched_off_180day_pairs.csv'));
assert(height(paired)==41 && numel(unique(paired.patient_id))==41);
source_diff=paired.R2_180-paired.R1_180;
keep=strcmpi(string(paired.paired_A_available),'true');
testosterone_diff=paired.A2_150_180(keep)-paired.A1_150_180(keep);
assert(numel(testosterone_diff)==18 && all(isfinite(source_diff)) && all(isfinite(testosterone_diff)));
f=figure('Visible','off','Color','w','Units','centimeters','Position',[1 1 18 19.5],'PaperPositionMode','auto');
positions={[.15 .755 .32 .18],[.65 .755 .32 .18],[.15 .485 .32 .18],[.65 .485 .32 .18]};
for k=1:4
 a=axes(f,'Units','normalized','Position',positions{k});v2_panel(root,['Fig3' char('a'+k-1)],a);
 switch k
  case 1
   ylabel(a,{'Mean OFF source','(nmol/L/day)'});
   text(a,.17,1.075,sprintf('Lower: %d   Higher: %d   Equal: %d',sum(source_diff<0),sum(source_diff>0),sum(source_diff==0)), ...
    'Units','normalized','FontName','Arial','FontSize',8.5,'VerticalAlignment','bottom','Clipping','off');
  case 2, ylabel(a,{'Change in supply','(nmol/L/day)'});
  case 3
   ylabel(a,{'Observed testosterone','(nmol/L)'});
   text(a,.17,1.075,sprintf('Lower: %d   Higher: %d   Equal: %d',sum(testosterone_diff<0),sum(testosterone_diff>0),sum(testosterone_diff==0)), ...
    'Units','normalized','FontName','Arial','FontSize',8.5,'VerticalAlignment','bottom','Clipping','off');
  case 4
   xlabel(a,{'Change in 180-day mean source','(nmol/L/day)'}); ylabel(a,{'Change in measured','late testosterone (nmol/L)'});
   tx=findall(a,'Type','text'); for j=1:numel(tx), if contains(string(tx(j).String),'R^2'),set(tx(j),'Position',[.98 .09 0],'VerticalAlignment','bottom','FontSize',10);end,end
   s=source_diff(keep); bothlower=sum(s<0 & testosterone_diff<0); bothhigher=sum(s>0 & testosterone_diff>0); opposite=sum(s.*testosterone_diff<0); zero=sum(s==0 | testosterone_diff==0);
   assert(bothlower+bothhigher+opposite+zero==18);
   text(a,.17,1.075,sprintf('Both lower: %d   higher: %d   opposite: %d',bothlower,bothhigher,opposite), ...
    'Units','normalized','FontName','Arial','FontSize',8,'VerticalAlignment','bottom','Clipping','off');
 end
 set(a,'FontSize',10);text(a,0,1.07,['(' char('a'+k-1) ')'],'Units','normalized','VerticalAlignment','bottom','FontWeight','bold','FontSize',12,'Clipping','off');
end
a=axes(f,'Units','normalized','Position',[.255 .065 .325 .300]);hold(a,'on');blue=[.13 .32 .43]; orange=[.80 .29 .13];
bounds=[min([x;y;0]) max([x;y;0])]; margin=.04*diff(bounds); limits=bounds+[-margin margin];
hline=plot(a,limits,limits,'--','Color',[.32 .36 .38],'LineWidth',1.0,'DisplayName','y = x');
xline(a,0,':','Color',[.4 .4 .4],'LineWidth',1);yline(a,0,':','Color',[.4 .4 .4],'LineWidth',1);
hother=scatter(a,x(~flag),y(~flag),36,blue,'o','LineWidth',1.15,'DisplayName','Other (n = 18)');
hgroup=scatter(a,x(flag),y(flag),36,orange,'filled','Marker','d','MarkerEdgeColor',[.55 .22 .12],'DisplayName','Nonlower onset, lower late (n = 23)');
xlim(a,limits);ylim(a,limits);axis(a,'square'); set(a,'FontName','Arial','FontSize',10,'LineWidth',1,'TickDir','out','Box','off');
xlabel(a,'Onset change \Delta\rho_0 (nmol/L/day)');ylabel(a,'Late change \Delta\rho_L (nmol/L/day)');
text(a,0,1.07,'(e)','Units','normalized','VerticalAlignment','bottom','FontWeight','bold','FontSize',12,'Clipping','off');
grid(a,'on');a.GridAlpha=.08;drawnow;
% Magnified view helps resolve clustered onset values; main axis retains all points and equal scales.
in=axes(f,'Units','normalized','Position',[.72 .075 .24 .15]);hold(in,'on');
plot(in,[-.025 .05],[-.025 .05],'--','Color',[.32 .36 .38],'LineWidth',.8,'HandleVisibility','off');xline(in,0,':','Color',[.45 .45 .45]);yline(in,0,':','Color',[.45 .45 .45]);
scatter(in,x(~flag),y(~flag),15,blue,'o','LineWidth',.8);scatter(in,x(flag),y(flag),15,orange,'filled','d');
xlim(in,[-.025 .05]);ylim(in,[-.45 .08]);title(in,{'Near-zero onset','differences'},'FontWeight','normal','FontSize',9);set(in,'FontName','Arial','FontSize',9,'Box','on','TickDir','out');
annotation(f,'textbox',[.66 .26 .33 .12],'String',{'\color[rgb]{0.80,0.29,0.13}\Delta\rho_0 \geq 0, \Delta\rho_L < 0 (n = 23)','\color[rgb]{0.13,0.32,0.43}Other patients (n = 18)','\color[rgb]{0,0,0}Dashed: \Delta I = 0; below: n = 35'},'Interpreter','tex','FontName','Arial','FontSize',9,'EdgeColor','none','FitBoxToText','off');
editable=findall(f,'-property','HandleVisibility');set(editable,'HandleVisibility','on');
v2_save(f,root,'Fig5_repeated_off_20261117');
raw=fullfile(root,'manuscript','figures','Fig5_repeated_off_20261117.pdf'); clean=fullfile(root,'manuscript','figures','Fig5_repeated_off_20261117.clean.pdf'); [status,~]=system(sprintf('pdftocairo -pdf "%s" "%s"',raw,clean)); assert(status==0,'Vector font cleanup failed'); movefile(clean,raw,'f');
end
