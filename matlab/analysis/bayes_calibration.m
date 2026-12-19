function R = bayes_calibration(W, nstep, burn, extra)
%BAYES_CALIBRATION Bayesian calibration (MCMC) of the static flashover model.
%
%   Calibrated parameters (theta) and prior distributions:
%     A        ~ U(100, 800)        AC arc constant
%     n        ~ U(0.30, 0.80)      AC arc exponent
%     beta_N   ~ U(0.10, 0.90)      NSDD exponent
%     eta_SiR  ~ logU(0.15, 2)      polymer wetting efficiency
%     kh_gamma ~ U(0.30, 2.0)       k_h table exponent (k_h^gamma)
%     sigma_m  ~ HalfNormal(0.05)   model discrepancy (log U50, shared by all observations)
%
%   Observations (literature; Gaussian likelihood on the log scale, variance s_i^2 + sigma_m^2):
%     Topalis 2001 standard porcelain and fog disc, ESDD 0.03-0.35 (2 x 5 points)
%       The relation itself is a fit: 2 independent pieces of information per
%       curve are assumed -> s = 0.06*sqrt(5/2)
%     Nan 2021 SiR, ESDD 0.2 / NSDD 1.0, hydrophilic HC7: 92 kV/m (84-97) -> s = 0.08
%     NSDD exponent b = 0.14 +- 0.02 (porcelain, NSDD 0.1 -> 1.0)   -> s = 0.046
%     U50(HC5.5)/U50(HC7) = 1.135-1.21 (Nan 2021)                    -> s = 0.032
%     U50(new SiR, HC2)/U50(HC7) ~ 1.3-2                             -> s = 0.215
%
%   Sampler: ensemble MCMC (utils/ensemble_mcmc.m), W walkers.
%   Posterior prediction: SiR 154 kV, scenarios R1/R2 (same as section 12):
%     (a) prior     : 16 parameters from the sensitivity-analysis ranges
%     (b) posterior : 5 calibrated parameters from the posterior + 11 parameters from the prior ranges
%     (c) posterior uncertainty of the calibrated parameters only (others nominal)
%
%   Outputs: results/bayes/*.csv, results/figures/bayes_*.png,
%            data/processed/bayes_posterior.mat
%
%   Virtual experiment design (extra): synthetic observations generated from the
%   nominal model, with uncertainty s = 0.05, are added to answer "how much would
%   the uncertainty shrink if this experiment were performed?":
%     E1: SiR 154 kV, ESDD 0.1, HC 5.5; NSDD = 0.1, 0.5, 2.0
%     E2: SiR 154 kV, ESDD 0.1, NSDD 0.2; HC = 2, 4, 7
%     E3: standard porcelain 154 kV string, NSDD 0.1; ESDD = 0.03, 0.06, 0.12, 0.25
%
%   Example: bayes_calibration(32, 4000, 1000)
%            bayes_calibration(32, 3000, 1000, {'E1','E2'})

if nargin < 1, W = 32; end
if nargin < 2, nstep = 3000; end
if nargin < 3, burn = round(nstep/3); end
if nargin < 4, extra = {}; end
root = startup_project();
prm0 = default_params();
tag = 'literature';  if ~isempty(extra), tag = ['literature+' strjoin(extra,'+')]; end
od = fullfile(root,'results','bayes',tag);  if ~isfolder(od), mkdir(od); end
fd = fullfile(root,'results','figures');
ensure_pool(20);
fprintf('=== Bayesian calibration: %s ===\n', tag);

D = setup_data(extra, prm0);
names = {'A','n','beta_N','eta_SiR','kh_gamma','sigma_m'};
lab   = {'A','n','\beta_N','\eta_{SiR}','\gamma_{kh}','\sigma_m'};
lpost = @(z) log_post(z, D, prm0);

% --- initialization: around the deterministic calibration ------------------------------
zc = [log(prm0.arc.AC.A) prm0.arc.AC.n prm0.layer.beta_N log(prm0.layer.eta_mat.SiR) 1 log(0.03)];
rng(5);
z0 = zc + [0.05 0.01 0.03 0.05 0.05 0.3] .* randn(W, numel(zc));
fprintf('Log-posterior at the deterministic calibration: %.2f\n', lpost(zc));
tic;
M = ensemble_mcmc(lpost, z0, nstep, 2);
fprintf('MCMC: %d walkers x %d steps, acceptance %.2f, %.0f s\n', W, nstep, M.acc, toc);

% --- posterior samples ------------------------------------------------------------------
C = M.chain(burn+1:end,:,:);
tau = arrayfun(@(i) iat(squeeze(C(:,:,i))), 1:size(C,3));
Z = reshape(C, [], size(C,3));
TH = [exp(Z(:,1)) Z(:,2) Z(:,3) exp(Z(:,4)) Z(:,5) exp(Z(:,6))];
[~, imax] = max(reshape(M.lp(burn+1:end,:),[],1));
q = prctile(TH, [5 50 95]);
det = [prm0.arc.AC.A prm0.arc.AC.n prm0.layer.beta_N prm0.layer.eta_mat.SiR 1 NaN];
T = table(names', mean(TH)', std(TH)', q(1,:)', q(2,:)', q(3,:)', TH(imax,:)', det', tau', ...
    numel(Z(:,1))./tau', 'VariableNames', {'parameter','mean','std','p05','p50','p95','MAP', ...
    'deterministic','tau_autocorr','N_eff'});
writetable(T, fullfile(od,'posterior_summary.csv'));
disp(T)
Rc = corr(TH);
writetable(array2table(Rc,'VariableNames',names,'RowNames',names), ...
    fullfile(od,'posterior_correlation.csv'),'WriteRowNames',true);
fprintf('corr(A, n) = %.3f | corr(A, beta_N) = %.3f | corr(n, beta_N) = %.3f\n', Rc(1,2), Rc(1,3), Rc(2,3));

% --- posterior predictive check (observations) --------------------------------------------------
rng(7);
ip = randi(size(TH,1), 400, 1);
PP = zeros(numel(ip), numel(D.y));
THp = TH(ip,:);
parfor k = 1:numel(ip)
    PP(k,:) = cal_pred(set_theta(prm0, THp(k,:)), D);
end
sm = THp(:,6);
PPn = PP + sqrt(D.s.^2 + sm.^2) .* randn(size(PP));      % includes observation noise
ppc = table(D.obs_name', exp(D.y'), exp(prctile(PP,50))', exp(prctile(PPn,5))', exp(prctile(PPn,95))', ...
    exp(cal_pred(prm0, D))', 'VariableNames', {'observation','value','posterior_median','p05','p95','deterministic'});
writetable(ppc, fullfile(od,'posterior_predictive_check.csv'));
disp(ppc)
cover = mean(D.y' >= prctile(PPn,5)' & D.y' <= prctile(PPn,95)');
fprintf('Fraction of observations inside the 90%% posterior predictive interval: %.2f\n', cover);

% --- U50 prediction bands (R1, R2) -----------------------------------------------------------
S = load(fullfile(root,'data','processed','profile_cache.mat'),'C');  CC = S.C;
P = CC(strcmp({CC.key},'SiR_composite|154|c|1')).P;
st = min(1 + 0.5*(min(P.E_seg_kVcm, P.Emax_kVcm)/4.2).^2, 5);
Rs = refscen();
Pp = parspec();                                     % section 12 ranges
calib = {'A','n','beta_N','eta_SiR','kh_gamma'};
nS = 4000;  rng(11);
Up = rand(nS, numel(Pp));                           % prior sample (unit)
ipost = randi(size(TH,1), nS, 1);
band = [];  UU = cell(numel(Rs),3);
for r = 1:numel(Rs)
    env = Rs(r).env;  env.stress = st;
    u0 = simulate_flashover(P, env, prm0).U50_kV;
    for mode = 1:3
        u = zeros(nS,1);
        THs = TH(ipost,:);
        parfor j = 1:nS
            pr = prm0;
            for i = 1:numel(Pp)
                isc = any(strcmp(Pp(i).name, calib));
                if mode == 1 || (mode == 2 && ~isc)
                    pr = apply_param(pr, Pp(i).name, umap(Up(j,i), Pp(i).lim, Pp(i).type));
                end
            end
            if mode >= 2, pr = set_theta(pr, THs(j,:)); end
            u(j) = simulate_flashover(P, env, pr).U50_kV;
        end
        UU{r,mode} = u/u0;
        p = prctile(u/u0, [5 25 50 75 95]);
        band = [band; {Rs(r).name, mode, p(1), p(2), p(3), p(4), p(5), (p(5)-p(1))/2}]; %#ok<AGROW>
    end
end
B = cell2table(band, 'VariableNames', {'scenario','case','p05','p25','p50','p75','p95','half_width'});
B.('case') = categorical(B.('case'), 1:3, {'prior (16 parameters)','posterior + 11 parameters prior','calibrated parameters only'});
writetable(B, fullfile(od,'U50_bands.csv'));
disp(B)

save(fullfile(od,'posterior.mat'), 'TH','names','T','Rc','burn','D','B','UU','extra');
if isempty(extra)
    save(fullfile(root,'data','processed','bayes_posterior.mat'), 'TH','names','T','Rc','M','burn','D','B','UU');
    plots(fd, M, burn, TH, lab, det, D, PP, PPn, UU, Rs);
end
R = struct('summary',T,'corr',Rc,'ppc',ppc,'bands',B);
end

% =========================================================================
function D = setup_data(extra, prm0)
D.extra = extra;
D.envF = @(E,N) env_defaults(struct('ESDD',E,'NSDD',N,'RH',100,'fog',1,'T',20, ...
    'rain',0,'t_dep',0,'t_wet',0,'years',0,'altitude',0,'vtype','AC'));
D.Pps = profile_cap_pin(struct('material','porcelain','D',25.5,'H',14.6,'L_disc',29.5,'n_ribs',2));
D.Ppf = profile_cap_pin(struct('material','porcelain','D',28.0,'H',14.6,'L_disc',44.0,'n_ribs',3));
D.Pc  = insulator_library(154, 'SiR_composite', 'c');
D.Esd = [0.03 0.05 0.1 0.2 0.35];
top = @(L,E) (0.12*L + 2.43) .* E.^-0.325;
y = [log(top(29.5,D.Esd)) log(top(44.0,D.Esd)) log(92) -0.14*log(10) log(1.172) log(sqrt(1.3*2))];
s = [0.06*sqrt(5/2)*ones(1,10) 0.08 0.02*log(10) log(1.21/1.135)/2 log(2/1.3)/2];
D.y = y;  D.s = s;
D.obs_name = [compose('Topalis std ESDD %.2f', D.Esd) compose('Topalis fog ESDD %.2f', D.Esd) ...
    {'SiR gradient kV/m (Nan 2021)','U(NSDD 1)/U(NSDD 0.1)','U50(HC5.5)/U50(HC7)','U50(HC2)/U50(HC7)'}];
% virtual experiments: synthetic observations from the nominal model (s = 0.05)
D.E1N = [0.1 0.5 2.0];  D.E2H = [2 4 7];  D.E3E = [0.03 0.06 0.12 0.25];
D.Pstr = insulator_library(154, 'porcelain_std', 'c');
nb = numel(D.y);
pe = cal_pred(prm0, D);
ne = numel(pe) - nb;
D.y = [D.y pe(nb+1:end)];  D.s = [D.s 0.05*ones(1,ne)];
nm = {};
if any(strcmp(extra,'E1')), nm = [nm compose('E1 SiR NSDD %.1f', D.E1N)]; end
if any(strcmp(extra,'E2')), nm = [nm compose('E2 SiR HC %d', D.E2H)]; end
if any(strcmp(extra,'E3')), nm = [nm compose('E3 porcelain string ESDD %.2f', D.E3E)]; end
D.obs_name = [D.obs_name nm];
end

function p = cal_pred(prm, D)
U = @(P,env) critical_flashover(P, layer_conductivity(P, env, prm), 'AC', prm, 0).U50_kV;
p1 = arrayfun(@(e) log(U(D.Pps, D.envF(e,0.1))), D.Esd);
p2 = arrayfun(@(e) log(U(D.Ppf, D.envF(e,0.1))), D.Esd);
e = D.envF(0.2, 1.0);
e.HC_override = 5.5;  u55 = U(D.Pc, e);
e.HC_override = 7;    u7  = U(D.Pc, e);
e.HC_override = 2;    u2  = U(D.Pc, e);
uN1 = U(D.Pps, D.envF(0.1, 1.0));  uN0 = U(D.Pps, D.envF(0.1, 0.1));
p = [p1 p2 log(u7/(D.Pc.L_arc/100)) log(uN1/uN0) log(u55/u7) log(u2/u7)];
if ~isfield(D,'extra'), return; end
if any(strcmp(D.extra,'E1'))
    for N = D.E1N
        e = D.envF(0.1, N);  e.HC_override = 5.5;  p(end+1) = log(U(D.Pc, e)); %#ok<AGROW>
    end
end
if any(strcmp(D.extra,'E2'))
    for h = D.E2H
        e = D.envF(0.1, 0.2);  e.HC_override = h;  p(end+1) = log(U(D.Pc, e)); %#ok<AGROW>
    end
end
if any(strcmp(D.extra,'E3'))
    for E = D.E3E
        p(end+1) = log(U(D.Pstr, D.envF(E, 0.1))); %#ok<AGROW>
    end
end
end

function prm = set_theta(prm, th)
prm = apply_param(prm, 'A', th(1));
prm = apply_param(prm, 'n', th(2));
prm = apply_param(prm, 'beta_N', th(3));
prm = apply_param(prm, 'eta_SiR', th(4));
prm = apply_param(prm, 'kh_gamma', th(5));
end

function lp = log_post(z, D, prm0)
A = exp(z(1)); n = z(2); bN = z(3); eta = exp(z(4)); g = z(5); sm = exp(z(6));
if A < 100 || A > 800 || n < 0.3 || n > 0.8 || bN < 0.1 || bN > 0.9 || ...
        eta < 0.15 || eta > 2 || g < 0.3 || g > 2 || sm > 0.5
    lp = -Inf; return
end
lpr = z(1) ...                         % A ~ U  -> Jacobian for log A
    - 0.5*(sm/0.05)^2 + z(6);          % sigma_m ~ HalfNormal(0.05), log-transform Jacobian
try
    p = cal_pred(set_theta(prm0, [A n bN eta g]), D);
catch
    lp = -Inf; return
end
v = D.s.^2 + sm^2;
lp = lpr - 0.5*sum((D.y - p).^2 ./ v + log(2*pi*v));
if ~isfinite(lp), lp = -Inf; end
end

function t = iat(X)
% Integrated autocorrelation time (walker-averaged autocorrelation, Sokal window c=5)
[n, ~] = size(X);
X = X - mean(X,1);
f = zeros(n,1);
for k = 1:size(X,2)
    a = ifft(abs(fft(X(:,k), 2*n)).^2);  a = real(a(1:n));
    f = f + a/a(1);
end
f = f/size(X,2);
taus = 2*cumsum(f) - 1;
m = find((1:n)' >= 5*taus, 1);
if isempty(m), m = n; end
t = taus(m);
end

function v = umap(u, lim, type)
switch type
    case 'lin', v = lim(1) + u*(lim(2)-lim(1));
    case 'log', v = exp(log(lim(1)) + u*(log(lim(2))-log(lim(1))));
end
end

function Pp = parspec()
Pp = struct('name',{},'lim',{},'type',{});
add = @(Pp,n,lim,t) [Pp struct('name',n,'lim',lim,'type',t)];
Pp = add(Pp,'A',[320 440],'lin');       Pp = add(Pp,'n',[0.40 0.48],'lin');
Pp = add(Pp,'c1',[330 410],'lin');      Pp = add(Pp,'beta_N',[0.30 0.60],'lin');
Pp = add(Pp,'eta_SiR',[0.27 0.39],'lin'); Pp = add(Pp,'kh_gamma',[0.7 1.3],'lin');
Pp = add(Pp,'RH50',[78 86],'lin');      Pp = add(Pp,'RHs',[2 6],'lin');
Pp = add(Pp,'HC0',[1.0 2.5],'lin');     Pp = add(Pp,'HCmax',[4.0 6.0],'lin');
Pp = add(Pp,'tau_age',[6 24],'log');    Pp = add(Pp,'tau_tr',[4 16],'log');
Pp = add(Pp,'dL_wet',[0.40 0.70],'lin'); Pp = add(Pp,'tau_w',[3 12],'log');
Pp = add(Pp,'m_alt',[0.40 0.70],'lin'); Pp = add(Pp,'dry',[510 690],'lin');
end

function R = refscen()
R(1).name = 'R1_fog_moderate';
R(1).env = env_defaults(struct('ESDD',0.1,'NSDD',0.2,'TB',0.5,'RH',92,'fog',0.5,'T',15, ...
    'rain',0,'altitude',1000,'years',10,'UV',1.2,'t_dep',72,'t_wet',6,'vtype','AC'));
R(2).name = 'R2_heavy_long';
R(2).env = env_defaults(struct('ESDD',0.3,'NSDD',1.0,'TB',0.3,'RH',98,'fog',1,'T',10, ...
    'rain',0,'altitude',1000,'years',20,'UV',1.2,'t_dep',24,'t_wet',24,'vtype','AC'));
end

function plots(fd, M, burn, TH, lab, det, D, PP, PPn, UU, Rs)
d = size(TH,2);
% corner plot
fg = figure('Visible','off','Position',[50 50 1100 1000]);
ii = randperm(size(TH,1), min(4000, size(TH,1)));
for i = 1:d
    for j = 1:i
        subplot(d, d, (i-1)*d + j);
        if i == j
            histogram(TH(:,i), 40, 'Normalization','pdf','EdgeColor','none','FaceColor',[0.2 0.4 0.8]);
            if isfinite(det(i)), xline(det(i),'r-','LineWidth',1.2); end
        else
            plot(TH(ii,j), TH(ii,i), '.', 'MarkerSize', 2, 'Color', [0.2 0.4 0.8 0.3]);
            if all(isfinite(det([i j]))), hold on; plot(det(j), det(i), 'r+','MarkerSize',10,'LineWidth',1.5); end
        end
        if i == d, xlabel(lab{j}); end
        if j == 1 && i > 1, ylabel(lab{i}); end
        set(gca,'FontSize',7)
    end
end
sgtitle('Posterior distribution (red: deterministic calibration)')
exportgraphics(fg, fullfile(fd,'bayes_corner.png'), 'Resolution',120);  close(fg);

% trace plot + posterior predictive check + U50 bands
fg = figure('Visible','off','Position',[50 50 1500 430]);
subplot(1,3,1);
plot(exp(M.chain(:,1:8,1)), 'LineWidth',0.5); xline(burn,'k--');
xlabel('step'); ylabel('A'); title('Trace plot (8 walkers)'); grid on
subplot(1,3,2);
k = numel(D.y);
lo = exp(prctile(PPn,5)); hi = exp(prctile(PPn,95)); md = exp(prctile(PP,50));
errorbar(1:k, md, md-lo, hi-md, 'bo', 'MarkerFaceColor','b'); hold on
plot(1:k, exp(D.y), 'kp', 'MarkerSize',9, 'MarkerFaceColor','y');
set(gca,'YScale','log','XTick',1:k,'XTickLabel',D.obs_name,'XTickLabelRotation',60,'FontSize',7, ...
    'TickLabelInterpreter','none');
ylim([0.5 200]);
legend({'posterior prediction (90%)','literature'},'Location','northeast'); grid on
title('Posterior predictive check')
subplot(1,3,3); hold on
cl = lines(3);  ls = {'-','--'};
for r = 1:numel(Rs)
    for m = 1:3
        [f, x] = ksdensity(UU{r,m});
        plot(x, f, 'Color', cl(m,:), 'LineStyle', ls{r}, 'LineWidth', 1.3);
    end
end
xline(1,'k:');
legend({'R1 prior','R1 posterior (+11 prior)','R1 calibrated only', ...
    'R2 prior','R2 posterior (+11 prior)','R2 calibrated only'},'FontSize',7,'Location','northeast');
xlabel('U50 / U50_{nominal}'); ylabel('probability density'); grid on
title('U50 uncertainty: prior and posterior')
exportgraphics(fg, fullfile(fd,'bayes_predictive.png'), 'Resolution',130);  close(fg);
end
