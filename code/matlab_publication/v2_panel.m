function v2_panel(root,id,ax)
% Observation and model panels.
addpath(fullfile(root,'code','matlab_primary'),'-end');
addpath(fullfile(root,'code','matlab_revision'),'-end');
addpath(fullfile(root,'code','matlab_publication'),'-end');
hold(ax,'on');set(ax,'FontName','Arial','FontSize',10,'Box','off','TickDir','out','LineWidth',1);
blue=[0 .447 .698]; orange=[.835 .369 0];
switch id
case {'Fig1a','Fig1b','Fig1c','Fig1d','Fig1e','Fig1f','Fig1g','Fig1h'}
    primary_panel(root,id,ax);
    l=findall(ax,'Type','line'); for j=1:numel(l), l(j).LineWidth=max(l(j).LineWidth,1.2);end
    s=findall(ax,'Type','scatter');for j=1:numel(s),s(j).SizeData=max(s(j).SizeData,14);s(j).MarkerFaceAlpha=.75;end
    if strcmp(id,'Fig1g'),ylabel(ax,'Testosterone log-MAE');elseif strcmp(id,'Fig1h'),ylabel(ax,'PSA log-MAE');end
case {'Fig2a','Fig2b','Fig2c','Fig2d'}
    publication_panel(root,id,ax);
    l=findall(ax,'Type','line');for j=1:numel(l),if l(j).LineWidth>=1,l(j).LineWidth=max(l(j).LineWidth,1.8);end,end
    xlim(ax,[0 180]);
case {'Fig3a','Fig3c'}
    t=readtable(fullfile(root,'results','matched_off_180day_pairs.csv'));
    if strcmp(id,'Fig3a'), a=t.R1_180;b=t.R2_180; y='Mean OFF supply (nmol/L/day)'; tag='n = 41; 32 lower / 9 higher';
    else, keep=strcmpi(string(t.paired_A_available),'true'); a=t.A1_150_180(keep);b=t.A2_150_180(keep);y='Observed testosterone (nmol/L)';tag='n = 18; 17 lower / 1 higher';end
    for j=1:numel(a),plot(ax,[1 2],[a(j) b(j)],'-','Color',[.70 .73 .75],'LineWidth',.8);end
    scatter(ax,ones(size(a)),a,24,blue,'filled');scatter(ax,2*ones(size(b)),b,24,orange,'filled');
    xlim(ax,[.7 2.3]);xticks(ax,[1 2]);xticklabels(ax,{'OFF 1','OFF 2'});ylabel(ax,y);
case 'Fig3b'
    t=readtable(fullfile(root,'results','matched_off_180day_pairs.csv'));
    rain(ax,t.delta_R,t.patient_id,'Change in supply (nmol/L/day)');
case 'Fig3d'
    t=readtable(fullfile(root,'results','matched_off_180day_pairs.csv'));t=t(strcmpi(string(t.paired_A_available),'true'),:);x=t.delta_R;y=t.delta_A_obs;
    xline(ax,0,':','Color',[.5 .5 .5]);yline(ax,0,':','Color',[.5 .5 .5]);scatter(ax,x,y,35,blue,'filled');p=polyfit(x,y,1);xx=linspace(min(x),max(x),100);plot(ax,xx,polyval(p,xx),'Color',orange,'LineWidth',2);r2=1-sum((y-polyval(p,x)).^2)/sum((y-mean(y)).^2);text(ax,.98,.06,sprintf('n = 18; R^2 = %.3f',r2),'Units','normalized','HorizontalAlignment','right','FontSize',9);xlabel(ax,'Change in supply (nmol/L/day)');ylabel(ax,'Change in observed testosterone (nmol/L)');
case {'Fig4a','Fig4b'}
    if strcmp(id,'Fig4a'),primary_panel(root,'Fig5a',ax);else,primary_panel(root,'Fig5b',ax);end
    legend(ax,'off');xlim(ax,[0 180]);set(ax,'FontSize',10);
    first=findobj(ax,'Type','line','DisplayName','first');
    second=findobj(ax,'Type','line','DisplayName','second');
    legend(ax,[first second],{'Earlier history','Later history'},'Location','northwest','Box','off','FontSize',8,'AutoUpdate','off');
case 'Fig4c'
    t=readtable(fullfile(root,'results','figure_data','Fig5c.csv'));ids=unique(t.patient_id);x=zeros(numel(ids),1);
    for j=1:numel(ids),v=sortrows(t(t.patient_id==ids(j),:),'x');x(j)=v.y(2)-v.y(1);end
    rain(ax,x,ids,'Scenario \DeltaA_{180} (nmol/L)');
case {'FigS2a','FigS2b','FigS2c','FigS2d','FigS2e','FigS2f'}
    keys=struct('a','Fig3a','b','Fig3b','c','Fig3c','d','Fig3d','e','Fig3e','f','Fig3f');
    primary_panel(root,keys.(id(end)),ax);
    switch id(end)
        case 'a', ylabel(ax,'Rate RMSE (nmol/L/day)');
        case 'b', ylabel(ax,'Analytic rate (nmol/L/day)');
        case 'c', ylabel(ax,'Patient rate error');
        case 'd', ylabel(ax,'Log trajectory difference');
        case 'e', ylabel(ax,'Approx. d\rho-hat / dD');
        case 'f', ylabel(ax,'Approx. d\rho-hat / d C-bar');
    end
end
set(ax,'FontName','Arial','FontSize',10,'LineWidth',1);
end

function rain(ax,v,ids,label)
% One point per patient; density is a descriptive Gaussian KDE only.
v=v(:);ids=ids(:);a=min(v);b=max(v);bw=max(1.06*std(v)*numel(v)^(-.2),1e-6);gridy=linspace(a,b,200);density=mean(exp(-.5*((gridy(:)-v')./bw).^2),2);density=.30*density/max(density);
patch(ax,[1-density' ones(1,numel(gridy))],[gridy fliplr(gridy)],[.61 .73 .79],'FaceAlpha',.65,'EdgeColor',[.25 .43 .52]);
% Match pandas/numpy's linear sample quantiles used in the manuscript tables.
q=interp1(1:numel(v),sort(v),1+(numel(v)-1)*[.25 .5 .75]);patch(ax,[.97 1.03 1.03 .97],[q(1) q(1) q(3) q(3)],'w','EdgeColor',[.15 .15 .15],'LineWidth',1.2);plot(ax,[.97 1.03],[q(2) q(2)],'k-','LineWidth',2);
jitter=1.08+.16*mod(ids*0.61803398875,1);scatter(ax,jitter,v,23,[0 .447 .698],'filled','MarkerFaceAlpha',.85);yline(ax,0,'--','Color',[.3 .3 .3]);xlim(ax,[.58 1.34]);xticks(ax,[]);ylabel(ax,label);
end
