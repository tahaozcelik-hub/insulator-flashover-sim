function run_pipeline(stages)
%RUN_PIPELINE Single entry point for all MATLAB parts of the study.
%
%   run_pipeline(stage)  or  run_pipeline({stage1, stage2, ...})
%
%   Stages (in dependency order; outputs are relative to the repository root):
%     'fem'          Module B  - insulator profiles + FEM / capacitance-ladder field
%                               -> data/processed/profile_cache.mat          (~90 s)
%     'calibration'  Module A  - calibration against literature targets
%                               -> data/processed/calibration.mat,
%                                  results/figures/calibration.png
%     'trends'       Module A  - one-at-a-time trends + single-scenario demo
%                               -> results/figures/trends_154kV.png, demo_single.png
%     'dataset'      Module C1 - static scenario dataset (100 000 rows, seed 2026)
%                               -> data/raw/dataset_static.csv (+ _meta.mat)  (~5 min)
%     'sensitivity'  Module A  - Sobol indices, tornado, U50 uncertainty band
%                               -> results/sensitivity/, results/figures/sens_*.png (~6 min)
%     'bayes'        Module A  - Bayesian (MCMC) calibration, literature only and
%                               with the virtual experiments E1, E2, E3, E1+E2+E3
%                               -> results/bayes/, data/processed/bayes_posterior.mat
%                                                                            (~35 min)
%     'leakage'      Module C2 - leakage-current feature table (dynamic Mayr arc)
%                               -> data/processed/leakage_table.mat
%     'timeseries'   Module C2 - leakage-current monitoring episodes (3000, seed 11)
%                               -> data/raw/timeseries.mat, timeseries_meta.csv
%                                                                 (~55 min, 20 workers)
%     'hc_impact'    Module A+D - effect of image-based HC errors on U50; needs the
%                               confusion matrices written by
%                               python/hydrophobicity/run_hc_suite.py
%                               -> results/ml_hc/hc_u50_impact.csv
%     'all'          every stage above except 'hc_impact', in this order
%     'demo'         quick check (< 1 min): single scenario (rewrites
%                               results/figures/demo_single.png) + a 200-row dataset
%                               written to tempdir
%
%   Parallel stages (sensitivity, bayes, leakage, timeseries) open a process pool
%   via utils/ensure_pool.m (Parallel Computing Toolbox).
%
%   Example:
%     cd <repo>/matlab
%     run_pipeline('demo')
%     run_pipeline({'fem','dataset'})

if nargin < 1 || isempty(stages), stages = 'demo'; end
if ischar(stages) || isstring(stages), stages = cellstr(stages); end
if any(strcmp(stages, 'all'))
    stages = {'fem','calibration','trends','dataset','sensitivity','bayes', ...
              'leakage','timeseries'};
end

root  = startup_project();
cache = fullfile(root, 'data', 'processed', 'profile_cache.mat');
raw   = fullfile(root, 'data', 'raw');
for d = {raw, fullfile(root,'data','processed'), fullfile(root,'results','figures')}
    if ~isfolder(d{1}), mkdir(d{1}); end
end

t0 = tic;
for s = 1:numel(stages)
    st = stages{s};
    fprintf('\n=== [run_pipeline] stage "%s" ===\n', st);
    switch st
        case 'fem'
            build_profile_cache(cache);
        case 'calibration'
            calibrate_model(true);
        case 'trends'
            validate_trends;
            demo_single;
        case 'dataset'
            generate_dataset(100000, cache, fullfile(raw, 'dataset_static.csv'), 2026);
        case 'sensitivity'
            sensitivity_analysis(8192, 8192);
        case 'bayes'
            bayes_calibration(32, 4000, 1000);
            bayes_calibration(32, 3000, 1000, {'E1'});
            bayes_calibration(32, 3000, 1000, {'E2'});
            bayes_calibration(32, 3000, 1000, {'E3'});
            bayes_calibration(32, 3000, 1000, {'E1','E2','E3'});
        case 'leakage'
            build_leakage_table(cache, fullfile(root, 'data', 'processed', 'leakage_table.mat'));
        case 'timeseries'
            generate_timeseries(3000, raw, 11);
        case 'hc_impact'
            hc_error_impact;
        case 'demo'
            demo_single;
            T = generate_dataset(200, cache, fullfile(tempdir, 'dataset_static_demo.csv'), 2026);
            fprintf('Demo dataset: %d rows, median U50 = %.1f kV\n', height(T), median(T.U50_kV));
        otherwise
            error('run_pipeline:stage', 'Unknown stage "%s". See help run_pipeline.', st);
    end
    fprintf('=== [run_pipeline] "%s" done, %.0f s elapsed ===\n', st, toc(t0));
end
end
