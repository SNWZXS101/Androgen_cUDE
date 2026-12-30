function draw_Fig3_individual_off
% Individual OFF sources and paired changes in recovery.
out=fileparts(mfilename('fullpath'));
root=fileparts(fileparts(out));
dat=fullfile(root,'results','individual_phase_source');
T=readtable(fullfile(dat,'individual_source_curves.csv'),'TextType','string');
P=readtable(fullfile(dat,'paired_off_features.csv'),'TextType','string');
assert(height(P)==41 && numel(unique(P.patient_id))==41);
assert(numel(unique(T.episode_id(T.phase=="OFF")))==82);
blue=[0 114 178]/255; orange=[213 94 0]/255; ink=[.18 .20 .21];
f=figure('Color','w','Units','centimeters','Position',[2 2 18 13.6], 'PaperPositionMode','auto','Visible','off');
tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
for k=1:2
 a=nexttile(tl,k); hold(a,'on');
 if k==1, id="093_01_OFF"; ttl='Representative OFF recovery'; display_id='Patient 93, first OFF'; else, id="016_03_OFF"; ttl='Nonmonotonic OFF profile'; display_id='Patient 16, second OFF'; end
 x=T(T.episode_id==id & T.phase=="OFF",:); assert(height(x)>0 && x.t(1)==0 && x.t(end)==180);
 plot(a,x.t,x.rho_neural,'-','Color',blue,'LineWidth',2.45);
 plot(a,x.t,x.rho_approx,'--','Color',orange,'LineWidth',2.15);
 xlim(a,[0 180]); xticks(a,0:45:180); ylabel(a,'Effective source (nmol L^{-1} day^{-1})'); xlabel(a,'Days since OFF');
 title(a,ttl,'FontWeight','normal','FontSize',10); text(a,.97,.78,display_id,'Units','normalized','FontSize',8.5,'Interpreter','none','Color',ink,'HorizontalAlignment','right','VerticalAlignment','top');
 if k==1, legend(a,{'Neural source','Analytical approximation'},'Location','southeast','Box','off','FontSize',8); end
 format_axes(a); label_panel(a,char('a'+k-1));
end
a=nexttile(tl,3);hold(a,'on');
for i=1:height(P), plot(a,[1 2],[P.first_late_approx(i),P.second_late_approx(i)],'-','Color',[.78 .81 .82],'LineWidth',0.85); end
scatter(a,ones(height(P),1),P.first_late_approx,17,blue,'filled','MarkerFaceAlpha',.9);
scatter(a,2*ones(height(P),1),P.second_late_approx,17,orange,'filled','MarkerFaceAlpha',.9);
xlim(a,[.7 2.3]); xticks(a,[1 2]); xticklabels(a,{'First OFF','Second OFF'}); ylabel(a,'Late source (nmol L^{-1} day^{-1})');
late_change=P.second_late_approx-P.first_late_approx;
assert(all(isfinite(late_change)));
late_counts=sprintf('Decrease %d; increase %d; equal %d',sum(late_change<0),sum(late_change>0),sum(late_change==0));
title(a,{'Paired late-OFF source',late_counts},'FontWeight','normal','FontSize',9); text(a,.05,.94,'n = 41','Units','normalized','FontSize',8.5,'VerticalAlignment','top'); format_axes(a);label_panel(a,'c');
a=nexttile(tl,4);hold(a,'on');
d=P.delta_increase_approx; assert(all(isfinite(d)) && numel(d)==41);
% Fixed deterministic spreading preserves one real value per patient.
jitter=linspace(-.23,.23,height(P))'; jitter=jitter(mod((0:height(P)-1)*17,height(P))+1);
xline(a,0,':','Color',[.42 .44 .45],'LineWidth',1.0);
scatter(a,d,jitter,19,blue,'filled','MarkerFaceAlpha',.78,'MarkerEdgeColor','none');
q=interp1(1:numel(d),sort(d),1+(numel(d)-1)*[.25 .5 .75]); plot(a,[q(1) q(3)],[.36 .36],'-','Color',orange,'LineWidth',2.2);
plot(a,q(2),.36,'d','Color',orange,'MarkerFaceColor',orange,'MarkerSize',5.0);
xlabel(a,'Second - first increment (nmol L^{-1} day^{-1})'); yticks(a,[]); ylim(a,[-.38 .48]);
increment_counts=sprintf('Decrease %d; increase %d; equal %d',sum(d<0),sum(d>0),sum(d==0));
title(a,{'Change in recovery increment',increment_counts},'FontWeight','normal','FontSize',9); text(a,.04,.93,'n = 41','Units','normalized','FontSize',8.5,'VerticalAlignment','top');
format_axes(a);label_panel(a,'d');
base=fullfile(out,'Fig3_individual_off');
obj=findall(f); for j=1:numel(obj), if isprop(obj(j),'HandleVisibility'), obj(j).HandleVisibility='on'; end; end
savefig(f,[base '.fig']); raw=[base '_matlab_raw.pdf']; exportgraphics(f,raw,'ContentType','vector'); [status,~]=system(sprintf('pdftocairo -pdf "%s" "%s"',raw,[base '.pdf'])); assert(status==0,'Vector PDF font cleanup failed; raw PDF retained.'); delete(raw); exportgraphics(f,[base '.png'],'Resolution',400);
close(f); g=openfig([base '.fig'],'invisible'); a=findall(g,'Type','axes'); assert(numel(a)==4); assert(~isempty(findall(g,'Type','line')) && ~isempty(findall(g,'Type','scatter')));
set(a(1),'LineWidth',get(a(1),'LineWidth')+.01); temp=fullfile(out,'Fig3_individual_off_editcheck.fig'); savefig(g,temp);close(g);g=openfig(temp,'invisible');assert(numel(findall(g,'Type','axes'))==4);close(g);delete(temp);
fprintf('Validated %d patients; increment median %.9f, IQR %.9f %.9f; lowered %d.\n',height(P),q(2),q(1),q(3),sum(d<0));
end
function format_axes(a)
set(a,'FontName','Arial','FontSize',9,'LineWidth',.75,'TickDir','out','Box','off','XColor',[.22 .24 .25],'YColor',[.22 .24 .25]); grid(a,'on'); a.GridAlpha=.12; a.GridColor=[.65 .68 .70];
end
function label_panel(a,s)
text(a,.00,1.02,['(' s ')'],'Units','normalized','FontSize',10,'FontWeight','bold','Clipping','off','VerticalAlignment','bottom');
end
