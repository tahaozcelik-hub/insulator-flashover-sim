function meta = generate_timeseries(nEp, outdir, seed, o)
%GENERATE_TIMESERIES Leakage current monitoring time-series dataset (parallel).
%
%   Each episode: a random insulator (design, voltage, class, grading ring), site type
%   and age; simulated for o.days days with a step of o.dt_h hours (simulate_episode).
%   Outputs (outdir):
%     timeseries.mat (-v7.3, HDF5): meas [nEp x nT x 10], hidden [nEp x nT x 10]
%     timeseries_meta.csv: episode properties
%
%   Example: generate_timeseries(2400, fullfile(root,'data','raw'), 11)

if nargin < 3 || isempty(seed), seed = 11; end
if nargin < 4, o = struct(); end
if ~isfield(o,'days'), o.days = 21; end
if ~isfield(o,'dt_h'), o.dt_h = 1/3; end
root = startup_project();
prm = default_params();
C  = load(fullfile(root,'data','processed','profile_cache.mat'),'C');  C = C.C;
LT = load(fullfile(root,'data','processed','leakage_table.mat'),'LT'); LT = LT.LT;
ckeys = {C.key};  lkeys = {LT.key};

designs = {'SiR_composite','EPDM_composite','porcelain_std','porcelain_fog','glass_std','glass_fog'};
wd = [0.30 0.10 0.15 0.15 0.15 0.15];
sites = {'coastal','industrial','desert','rural','continental'};
ws = [0.30 0.20 0.15 0.15 0.20];
levels = [34.5 154 380];  classes = {'a','b','c','d','e'};

rng(seed);
cfg = struct('design',{},'V',{},'sps',{},'ring',{},'site',{},'years',{},'seed',{});
for e = 1:nEp
    d = designs{randsample(6,1,true,wd)};  V = levels(randi(3));  s = classes{randi(5)};
    ring = (V==154 && rand<0.4) || (V==380 && rand<0.8);
    cfg(e) = struct('design',d,'V',V,'sps',s,'ring',ring, ...
        'site',sites{randsample(5,1,true,ws)},'years',30*rand,'seed',seed*100000+e);
end

nT = round(o.days*24/o.dt_h);
meas = zeros(nEp, nT, 10, 'single');  hidden = zeros(nEp, nT, 10, 'single');
SP = cell(nEp,1);
ensure_pool(20);
tic
parfor e = 1:nEp
    c = cfg(e);
    rng(c.seed);
    key = sprintf('%s|%g|%s|%d', c.design, c.V, c.sps, c.ring);
    P = C(strcmp(ckeys, key)).P;  L = LT(strcmp(lkeys, key));
    site = site_catalog(c.site);
    E = simulate_episode(P, L, site, c.years, prm, o);
    meas(e,:,:) = E.meas;  hidden(e,:,:) = E.hidden;
    SP{e} = site;
end
fprintf('%d episodes, %.0f s\n', nEp, toc);

% --- meta table ------------------------------------------------------------
meta = struct2table(cfg);
sp = [SP{:}];
meta.rE = [sp.rE]'; meta.rN = [sp.rN]'; meta.altitude = [sp.alt]'; meta.UV = [sp.UV]';
meta.kappa_rain = [sp.kappa_rain]'; meta.Tm = [sp.Tm]'; meta.p_storm = [sp.p_storm]';
for e = 1:nEp
    P = C(strcmp(ckeys, sprintf('%s|%g|%s|%d', cfg(e).design, cfg(e).V, cfg(e).sps, cfg(e).ring))).P;
    meta.material{e} = P.material;  meta.L_creep_cm(e) = P.L_creep;  meta.L_arc_cm(e) = P.L_arc;
    meta.form_factor(e) = P.F;  meta.D_avg_cm(e) = P.D_avg;  meta.USCD(e) = P.USCD;
    meta.V_service_kV(e) = P.Um_kV/sqrt(3);
end
mg = squeeze(hidden(:,:,8));
meta.frac_risk = mean(mg < 1, 2);
meta.min_margin = min(mg, [], 2);
fprintf('Fraction of at-risk steps: %.3f | episodes with at least one at-risk step: %.3f\n', ...
    mean(mg(:) < 1), mean(any(mg < 1, 2)));

meas_names = {'I_pk_mA','I_rms_mA','h3','h5','pulse_rate','T_C','RH','rain_mmh','wind_ms','hour'}; %#ok<NASGU>
hidden_names = {'ESDD','NSDD','TB','fog','HC','sigma_uS','U50_kV','margin','storm','R_log10'}; %#ok<NASGU>
dt_h = o.dt_h; %#ok<NASGU>
save(fullfile(outdir,'timeseries.mat'), 'meas','hidden','meas_names','hidden_names','dt_h','-v7.3');
writetable(meta, fullfile(outdir,'timeseries_meta.csv'));
end
