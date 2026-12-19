function T = generate_dataset(N, cachefile, outfile, seed)
%GENERATE_DATASET Generates a static-scenario dataset from the physical model.
%
%   T = generate_dataset(N, cachefile, outfile, seed)
%
%   Sampling: Latin hypercube (continuous variables) + categorical choices.
%   Physical consistency rules:
%     - RH >= 95 % if fog is present, RH >= 85 % if rain is present
%     - ageing/UV/transfer have no effect for porcelain/glass (HC = 7)
%     - grading ring only for 154 / 380 kV (80% probability at 380 kV, 40% at 154 kV)
%     - DC only at the 154 / 380 kV levels (25%)
%   Output: input features + targets (U50, safety margin, risk class ...)

if nargin < 1 || isempty(N), N = 20000; end
if nargin < 4 || isempty(seed), seed = 42; end
rng(seed);
prm = default_params();
S = load(cachefile, 'C');  C = S.C;
keys = {C.key};

designs = {'SiR_composite','EPDM_composite','porcelain_std','porcelain_fog','glass_std','glass_fog'};
w_des   = [0.30 0.14 0.16 0.14 0.13 0.13];          % weighted toward silicone
levels  = [34.5 154 380];
classes = {'a','b','c','d','e'};

U = lhsdesign(N, 13);                               % [0,1]^13
logu = @(u,a,b) exp(log(a) + u*(log(b)-log(a)));

rows = cell(N,1);
tic;
for k = 1:N
    u = U(k,:);
    des = designs{randsample(numel(designs),1,true,w_des)};
    V   = levels(randi(3));
    sps = classes{randi(5)};
    ring = false;
    if V == 154, ring = rand < 0.4; elseif V == 380, ring = rand < 0.8; end
    vtype = 'AC';
    if V > 100 && rand < 0.25, vtype = 'DC'; end

    idx = find(strcmp(keys, sprintf('%s|%g|%s|%d', des, V, sps, ring)), 1);
    P = C(idx).P;

    env = struct();
    env.ESDD = logu(u(1), 0.005, 0.6);
    env.NSDD = logu(u(2), 0.02, 4.0);
    env.TB   = logu(u(3), 0.1, 1.0);
    env.T    = 1 + 39*u(4);
    % weather regime: dry-humid / fog-dew / rain
    regime = rand;
    if regime < 0.30          % humid air, no fog
        env.fog = 0; env.rain = 0;  env.RH = 50 + 50*u(5);
    elseif regime < 0.75      % fog / dew
        env.fog = 0.2 + 0.8*u(6); env.rain = 0; env.RH = 95 + 5*u(5);
    else                      % rain (light - heavy)
        env.fog = 0; env.rain = logu(u(6), 0.2, 25); env.RH = 85 + 15*u(5);
    end
    env.kappa_rain = logu(u(7), 10, 500);
    env.altitude = 2500*u(8);
    env.vtype = vtype;
    env.years = 30*u(9);
    env.UV    = 0.6 + 1.0*u(10);
    env.t_dep = logu(u(11), 0.5, 1000);
    env.t_wet = logu(u(12), 0.05, 48);
    % per-segment ageing acceleration (FEM); the end-fitting corner singularity
    % is excluded and the factor is capped at 5
    Eloc = min(P.E_seg_kVcm, P.Emax_kVcm);
    env.stress = min(1 + 0.5*(Eloc/4.2).^2, 5);

    r = simulate_flashover(P, env, prm);

    rows{k} = {des, P.material, P.family, V, sps, double(ring), vtype, ...
        P.L_creep, P.L_arc, P.F, P.D_avg, P.CF, P.kappa, P.n_units, P.USCD, P.Emax_kVcm, ...
        env.ESDD, env.NSDD, env.TB, env.RH, env.T, env.fog, env.rain, env.kappa_rain, ...
        env.altitude, env.years, env.UV, env.t_dep, env.t_wet, ...
        r.HC, r.k_h, r.sigma_uS, r.I_leak_mA, r.x_crit, ...
        r.U50_kV, r.U_pollution_kV, double(r.dry_limited), r.E_creep_kVm, r.V_service_kV, r.margin, r.P_fo};
    if mod(k, 2000) == 0, fprintf('%d / %d  (%.0f s)\n', k, N, toc); end
end

vn = {'design','material','family','Vsys_kV','sps','ring','vtype', ...
    'L_creep_cm','L_arc_cm','form_factor','D_avg_cm','CF','kappa','n_units','USCD','Emax_kVcm', ...
    'ESDD','NSDD','TB','RH','T_C','fog','rain_mmh','kappa_rain','altitude_m', ...
    'years','UV','t_dep_h','t_wet_h', ...
    'HC','k_h','sigma_uS','I_leak_mA','x_crit', ...
    'U50_kV','U_pollution_kV','dry_limited','E_creep_kVm','V_service_kV','margin','P_fo'};
T = cell2table(vertcat(rows{:}), 'VariableNames', vn);

% risk class (safety margin = U50 / service voltage)
% U50 - 2*sigma (sigma = 8%) ~ 0.84*U50 is the withstand level: margin >= 1.2
% meets the withstand criterion.
edges = [-Inf 1.0 1.2 1.5 Inf];
lbl   = {'high','medium','low','safe'};
T.risk = categorical(discretize(T.margin, edges), 1:4, lbl);
T.flashover_service = double(T.margin < 1.0);

if nargin >= 3 && ~isempty(outfile)
    writetable(T, outfile);
    meta.prm = prm; meta.N = N; meta.seed = seed; meta.created = char(datetime('now'));
    meta.risk_edges = edges; meta.risk_labels = lbl;
    save(strrep(outfile,'.csv','_meta.mat'), 'meta');
    fprintf('Saved: %s  (%d rows)\n', outfile, height(T));
end
end
