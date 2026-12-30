function phase_panel(root, panel, ax)
% Population is first averaged within each patient, then across patients.
base=fullfile(root,'results','phase_onoff');
blue=[0 .447 .698]; orange=[.835 .369 0]; gray=[.77 .80 .82];
hold(ax,'on');box(ax,'off');grid(ax,'off');set(ax,'FontName','Arial','FontSize',8,'LineWidth',.7,'TickDir','out');
if any(panel=='abcd')
 C=readtable(fullfile(base,'population_phase_curves.csv'),'TextType','string');
 P=readtable(fullfile(base,'patient_phase_mean_curves.csv'),'TextType','string');
 S=readtable(fullfile(base,'population_phase_symbolic_predictions.csv'),'TextType','string');
 F=readtable(fullfile(base,'clinical_formula_curves.csv'),'TextType','string');
 B=readtable(fullfile(base,'clinical_observed_bins.csv'),'TextType','string');
 if any(panel=='ac'),ph="ON"; col=blue; else,ph="OFF";col=orange;end
 c=sortrows(C(upper(string(C.phase))==ph,:),'elapsed_day');p=P(upper(string(P.phase))==ph,:);s=sortrows(S(upper(string(S.phase))==ph,:),'elapsed_day');
 rates=sortrows(F(upper(string(F.phase))==ph,:),'elapsed_day');obs=B(upper(string(B.phase))==ph,:);
 if any(panel=='ab')
   ids=unique(p.patient_id);for k=1:numel(ids),v=sortrows(p(p.patient_id==ids(k),:),'elapsed_day');plot(ax,v.elapsed_day,v.rho,'Color',gray,'LineWidth',.35,'HandleVisibility','off');end
   patch(ax,[c.elapsed_day;flipud(c.elapsed_day)],[c.q25;flipud(c.q75)],col,'FaceAlpha',.15,'EdgeColor','none','DisplayName','Patient IQR');
   plot(ax,c.elapsed_day,c.mean,'Color',col,'LineWidth',1.8,'DisplayName','Patient-weighted neural mean');
   plot(ax,s.elapsed_day,s.prediction,'--','Color',[.15 .15 .15],'LineWidth',1.2,'DisplayName','Symbolic approximation');
   plot(ax,rates.elapsed_day,rates.reference_rho,':','Color',[.35 .35 .35],'LineWidth',1.3,'DisplayName','Simple exponential');
   ylabel(ax,'Effective supply (nmol L^{-1} d^{-1})');if panel=='a',xp=.35;else,xp=.97;end;text(ax,xp,.95,sprintf('n = %d',numel(ids)),'Units','normalized','HorizontalAlignment','right','VerticalAlignment','top','FontSize',8);
   if panel=='b',legend(ax,'Location','northwest','Box','off','FontSize',6);end
   if panel=='a'
     drawnow;pos=ax.Position;sub=axes('Parent',ancestor(ax,'figure'),'Units','normalized','Position',[pos(1)+.43*pos(3),pos(2)+.43*pos(4),.49*pos(3),.43*pos(4)],'Color','w','FontName','Arial','FontSize',6,'LineWidth',.5,'Box','on','TickDir','out');hold(sub,'on');
     w=c.elapsed_day<=7;z=s.elapsed_day<=7;w2=rates.elapsed_day<=7;patch(sub,[c.elapsed_day(w);flipud(c.elapsed_day(w))],[c.q25(w);flipud(c.q75(w))],col,'FaceAlpha',.15,'EdgeColor','none');plot(sub,c.elapsed_day(w),c.mean(w),'Color',col,'LineWidth',1.2);plot(sub,s.elapsed_day(z),s.prediction(z),'--','Color',[.15 .15 .15],'LineWidth',.9);plot(sub,rates.elapsed_day(w2),rates.reference_rho(w2),':','Color',[.35 .35 .35],'LineWidth',1);xlim(sub,[0 7]);title(sub,'First 7 days','FontWeight','normal','FontSize',6);
   end
 else
   plot(ax,rates.elapsed_day,rates.neural_A,'Color',col,'LineWidth',1.6,'DisplayName','Neural mean A');
   plot(ax,rates.elapsed_day,rates.symbolic_A,'--','Color',[.15 .15 .15],'LineWidth',1.1,'DisplayName','Symbolic-driven A');
   plot(ax,rates.elapsed_day,rates.reference_A,':','Color',[.4 .4 .4],'LineWidth',1.2,'DisplayName','Reference-driven A');
   center=(obs.bin_start+obs.bin_end)/2;errorbar(ax,center,obs.median,obs.median-obs.q25,obs.q75-obs.median,'o','Color',[.25 .25 .25],'MarkerFaceColor','w','MarkerSize',3,'LineStyle','none','LineWidth',.6,'DisplayName','Observed median / IQR');
   for j=1:height(obs),text(ax,center(j),obs.q75(j),sprintf(' %d',obs.n_patients(j)),'Color',[.35 .35 .35],'FontSize',5,'VerticalAlignment','bottom');end
   ylabel(ax,'Serum testosterone (nmol L^{-1})');
 end
 xlabel(ax,sprintf('Days since recorded %s switch',ph));xlim(ax,[0 180]);
elseif panel=='e'
 t=readtable(fullfile(root,'results','figure_data','Fig2c.csv'),'TextType','string');ids=unique(t.patient_id(isfinite(t.patient_id)));
 for j=1:numel(ids),v=sortrows(t(t.patient_id==ids(j),:),'x');if height(v)==2,plot(ax,v.x,v.y,'-','Color',[.8 .82 .83],'LineWidth',.5,'HandleVisibility','off');end;end
 for j=1:2,v=t(t.x==j,:);col=blue;if j==2,col=orange;end;scatter(ax,v.x,v.y,14,col,'filled','MarkerFaceAlpha',.7);end
 xticks(ax,[1 2]);xticklabels(ax,{'ON','OFF'});xlim(ax,[.6 2.4]);ylabel(ax,'Mean supply (nmol L^{-1} d^{-1})');xlabel(ax,'Recorded phase');
elseif panel=='f'
 T=readtable(fullfile(base,'patient_phase_mean_curves.csv'),'TextType','string');t=T(upper(string(T.phase))=="OFF",:);ids=unique(t.patient_id);x=(0:180)';Z=nan(numel(ids),numel(x));endval=nan(numel(ids),1);amp=endval;
 for j=1:numel(ids),v=sortrows(t(t.patient_id==ids(j),:),'elapsed_day');y=interp1(v.elapsed_day,v.rho,x,'linear');amp(j)=max(abs(v.rho-v.rho(1)));if amp(j)>.02,Z(j,:)=(y-y(1))'/amp(j);end;if isfinite(Z(j,end)),endval(j)=Z(j,end);end;end
 [~,order]=sort(endval,'descend','MissingPlacement','last');Z=Z(order,:);ids=ids(order);amp=amp(order);imagesc(ax,x,1:numel(ids),Z,'AlphaData',double(isfinite(Z)));set(ax,'YDir','normal','Color',[.9 .91 .92]);
 n=128;map=[linspace(0,1,n)' linspace(.447,1,n)' linspace(.698,1,n)';linspace(1,.835,n)' linspace(1,.369,n)' linspace(1,0,n)'];colormap(ax,map);clim(ax,[-1 1]);c=colorbar(ax);c.Label.String='Normalized change';xlim(ax,[0 180]);ylim(ax,[.5 numel(ids)+.5]);xlabel(ax,'Days since recorded OFF switch');ylabel(ax,'Patient rank');
 writetable(table((1:numel(ids))',ids(:),amp(:),'VariableNames',{'patient_rank','patient_id','amplitude'}),fullfile(base,'population_heatmap_rank.csv'));
end
end
