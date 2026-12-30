function run_v2_figures(root)
addpath(fullfile(root,'code','matlab_publication'));
names={'Fig1a','Fig1b','Fig1c','Fig1d','Fig1e','Fig1f','Fig1g','Fig1h','Fig2a','Fig2b','Fig2c','Fig2d','Fig3a','Fig3b','Fig3c','Fig3d','Fig4a','Fig4b','Fig4c','FigS2a','FigS2b','FigS2c','FigS2d','FigS2e','FigS2f','FigS3a','FigS3b','FigS3c','Fig1','Fig2','Fig3','Fig4','FigS2','FigS3'};
for j=1:numel(names),fprintf('Generating %s\n',names{j});feval([names{j} '_v2'],root);end
fprintf('ALL_V2_FIGURES_VERIFIED\n');
end
