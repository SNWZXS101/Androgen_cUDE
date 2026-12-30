function draw_individual_phase_source
% Figures are based exclusively on saved same-window source trajectories.
here=fileparts(mfilename('fullpath')); root=fileparts(fileparts(here));
r=fullfile(root,'results','individual_phase_source');
C=readtable(fullfile(r,'individual_source_curves.csv'),'TextType','string');
P=readtable(fullfile(r,'paired_off_features.csv'),'TextType','string');
assert(height(P)==41 && numel(unique(P.patient_id))==41);
assert(all(ismember(["patient_id","episode_id","phase","t","rho_neural","rho_approx"],string(C.Properties.VariableNames))));
ids=unique(C.episode_id(C.phase=="OFF"),'stable'); assert(numel(ids)==82);
err=zeros(numel(ids),1);
for j=1:numel(ids)
    ix=C.episode_id==ids(j); t=C.t(ix); dif=C.rho_approx(ix)-C.rho_neural(ix);
    err(j)=sqrt(trapz(t,dif.^2)/(t(end)-t(1)));
end
% Selection is deterministic and based on numerical error, not fit appearance.
[~,mi]=min(abs(err-median(err))); [~,wo]=max(err); pick=[mi wo];
f=figure('Color','w','Position',[60 60 1440 960]); tl=tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
for k=1:2
    a=nexttile(tl); ix=C.episode_id==ids(pick(k)); t=C.t(ix);
    plot(a,t,C.rho_neural(ix),'-','Color',[0.13 0.36 0.51],'LineWidth',2.3); hold(a,'on');
    plot(a,t,C.rho_approx(ix),'--','Color',[0.78 0.37 0.19],'LineWidth',2.3);
    xlabel(a,'Days since OFF'); ylabel(a,'Source (nmol/L/day)');
    title(a,sprintf('%s: %s',char('a'+k-1),ids(pick(k))),'Interpreter','none');
    if k==1, legend(a,{'Neural source','Phase approximation'},'Location','best','Box','off'); end
    style(a);
end
pairplot(nexttile(tl),P.first_late_approx,P.second_late_approx,'Late source (nmol/L/day)','c');
pairplot(nexttile(tl),P.first_increase_approx,P.second_increase_approx,'Recovery increment (nmol/L/day)','d');
savecheck(f,fullfile(here,'individual_phase_main')); close(f);

% One PDF of all 82 windows, and editable page FIG/PNG, without deleting any window.
pdfname=fullfile(here,'OFF_82_window_atlas.pdf'); if exist(pdfname,'file'), delete(pdfname); end
for page=1:ceil(numel(ids)/8)
    f=figure('Color','w','Position',[50 50 1450 950]); tl=tiledlayout(f,4,2,'TileSpacing','compact','Padding','compact');
    for j=(page-1)*8+1:min(page*8,numel(ids))
        a=nexttile(tl); ix=C.episode_id==ids(j);
        plot(a,C.t(ix),C.rho_neural(ix),'-','Color',[0.13 0.36 0.51],'LineWidth',1.8); hold(a,'on');
        plot(a,C.t(ix),C.rho_approx(ix),'--','Color',[0.78 0.37 0.19],'LineWidth',1.8);
        title(a,sprintf('%s  RMSE %.3f',ids(j),err(j)),'Interpreter','none');
        xlabel(a,'Days since OFF'); ylabel(a,'Source'); style(a);
    end
    exportgraphics(f,pdfname,'ContentType','vector','Append',page>1);
    savecheck(f,fullfile(here,sprintf('OFF_atlas_page_%02d',page))); close(f);
end
% ON summary uses per-patient mean window RMSE, respecting patient equality.
O=C(C.phase=="ON",:); onids=unique(O.episode_id,'stable'); assert(numel(onids)==117);
patients=unique(O.patient_id); assert(numel(patients)==63);
patienterr=zeros(numel(patients),1);
for j=1:numel(patients)
    sub=O(O.patient_id==patients(j),:); wins=unique(sub.episode_id); val=zeros(numel(wins),1);
    for k=1:numel(wins)
        x=sub(sub.episode_id==wins(k),:); val(k)=sqrt(trapz(x.t,(x.rho_approx-x.rho_neural).^2)/(x.t(end)-x.t(1)));
    end
    patienterr(j)=mean(val);
end
f=figure('Color','w','Position',[100 100 1200 600]); tl=tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
a=nexttile(tl); hold(a,'on');
% Each person contributes one average of his or her windows to both means.
grid=(0:180)'; mn=zeros(numel(grid),numel(patients)); ma=mn;
for j=1:numel(patients)
 sub=O(O.patient_id==patients(j),:); wins=unique(sub.episode_id); nn=zeros(numel(grid),numel(wins)); aa=nn;
 for k=1:numel(wins), x=sub(sub.episode_id==wins(k),:); nn(:,k)=interp1(x.t,x.rho_neural,grid); aa(:,k)=interp1(x.t,x.rho_approx,grid); end
 mn(:,j)=mean(nn,2); ma(:,j)=mean(aa,2);
end
plot(a,grid,mean(mn,2),'-','Color',[0.13 0.36 0.51],'LineWidth',2.3); plot(a,grid,mean(ma,2),'--','Color',[0.78 0.37 0.19],'LineWidth',2.3);
xlabel(a,'Days since ON'); ylabel(a,'Source (nmol/L/day)'); title(a,'Patient-weighted ON source'); legend(a,{'Neural','Approximation'},'Box','off'); style(a);
a=nexttile(tl); histogram(a,patienterr,12,'FaceColor',[0.39 0.61 0.66],'EdgeColor','none'); xlabel(a,'Patient-averaged window RMSE'); ylabel(a,'Patients'); title(a,'ON approximation error (n = 63)'); style(a);
savecheck(f,fullfile(here,'ON_phase_supplement')); close(f);
fid=fopen(fullfile(here,'figure_case_selection.txt'),'w'); fprintf(fid,'OFF panel a: median window-RMSE-nearest %s (%.8g); b: worst RMSE %s (%.8g). Computed over all 82 windows with trapezoidal time weighting. All windows shown in atlas.\n',ids(mi),err(mi),ids(wo),err(wo)); fclose(fid);
end
function pairplot(a,x,y,ylab,panel)
hold(a,'on'); for i=1:numel(x), plot(a,[1 2],[x(i) y(i)],'-','Color',[0.75 0.80 0.81],'LineWidth',0.65); end
scatter(a,ones(size(x)),x,18,[0.24 0.43 0.52],'filled'); scatter(a,2*ones(size(y)),y,18,[0.78 0.39 0.24],'filled');
xlim(a,[0.7 2.3]); xticks(a,[1 2]); xticklabels(a,{'First OFF','Second OFF'}); ylabel(a,ylab); title(a,panel); style(a);
end
function style(a)
set(a,'FontName','Arial','FontSize',13,'LineWidth',0.8,'TickDir','out','Box','off'); grid(a,'on'); a.GridAlpha=.12;
end
function savecheck(f,prefix)
savefig(f,[prefix '.fig']); exportgraphics(f,[prefix '.png'],'Resolution',200); exportgraphics(f,[prefix '.pdf'],'ContentType','vector');
g=openfig([prefix '.fig'],'invisible'); a=findall(g,'Type','axes'); assert(~isempty(a));
set(a(1),'LineWidth',get(a(1),'LineWidth')+0.01); tmp=[prefix '_verification.fig']; savefig(g,tmp); close(g);
g=openfig(tmp,'invisible'); assert(~isempty(findall(g,'Type','axes'))); close(g); delete(tmp);
end
