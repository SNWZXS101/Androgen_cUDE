function plot_study(atlas)
% Empirical figures for the six-state analysis. Figure 1 is a schematic.
if nargin == 0, atlas = false; end
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'manuscript','figures');
addpath(out, fullfile(root,'code','matlab_publication'), ...
    fullfile(root,'code','matlab_primary'), fullfile(root,'code','matlab_revision'));
old = getenv('CUDE_PLOT_OUTPUT');
reset = onCleanup(@() setenv('CUDE_PLOT_OUTPUT',old));
setenv('CUDE_PLOT_OUTPUT','');
rng(20261105,'twister');
inputs = {'Fig1','Fig2','Fig3_individual_off','Fig5_repeated_off_20261117',...
          'Fig4','FigS2_recovery_robustness_20261117'};
names = {'Figure_2','Figure_3','Figure_4','Figure_5','Figure_6','Figure_S2'};
for k=1:6
    switch k
        case 1
            Fig1_v2(root);
        case 2
            Fig2_v2(root);
        case 3
            draw_Fig3_individual_off;
        case 4
            Fig5_repeated_off_20261117(root);
        case 5
            Fig4_v2(root);
        case 6
            FigS2_recovery_robustness_20261117(root);
    end
    for ext={'.fig','.png','.pdf'}
        movefile(fullfile(out,[inputs{k} ext{1}]),fullfile(out,[names{k} ext{1}]),'f');
    end
    f = openfig(fullfile(out,[names{k} '.fig']),'new','invisible');
    assert(~isempty(findall(f,'Type','axes')));
    close(f);
    fprintf('%s\n',names{k});
end
if atlas
    for sub={'fig','png'}
        path=fullfile(root,'figures','primary',sub{1});
        if ~exist(path,'dir'), mkdir(path); end
    end
    par=readtable(fullfile(root,'results','primary_patient_parameters.csv'));
    for id=par.patient_id'
        for kind={'androgen','PSA'}
            feval(sprintf('primary_patient_%03d_%s',id,kind{1}),root);
        end
    end
end
end
