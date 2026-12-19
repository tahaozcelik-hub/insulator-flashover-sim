function sensitivity_analysis(N_env, N_prm)
%SENSITIVITY_ANALYSIS Global sensitivity analysis (Sobol) of the static flashover model.
%
%   A) External conditions: 13 environmental inputs, model parameters nominal.
%      Output log10(U50). Cases:
%      - SiR 34.5 kV, class c
%      - SiR 154 kV, class c, with grading ring
%      - porcelain 154 kV, class c, with grading ring
%   B) Model parameters (epistemic uncertainty): 16 parameters, in two reference
%      scenarios (R1 moderate fog, R2 heavy pollution with long wetting), SiR 154 kV.
%      In addition, a tornado analysis (one-at-a-time lower/upper bounds) and the
%      U50 uncertainty distribution.
%   Outputs: results/sensitivity/*.csv, results/figures/sens_*.png
%
%   Example: sensitivity_analysis(4096, 2048)

if nargin < 1, N_env = 4096; end
if nargin < 2, N_prm = 2048; end
root = startup_project();
prm0 = default_params();
S = load(fullfile(root,'data','processed','profile_cache.mat'),'C');  C = S.C;
keys = {C.key};
od = fullfile(root,'results','sensitivity');  if ~isfolder(od), mkdir(od); end
fd = fullfile(root,'results','figures');
if N_env == 0           % only redraw the figures from saved results
    L = load(fullfile(od,'sensitivity.mat'));
    plots(fd, L.ESP, L.SE, L.ctit, L.Pp, L.SP, L.TOR, L.R, L.U50n);  return
end
ensure_pool(20);

% ---- A) external conditions -------------------------------------------------------
Eall = envspec();
Ecnd = Eall(~ismember({Eall.name}, {'ESDD','NSDD'}));   % pollution level is known
cases = {'SiR_composite|34.5|c|0','SiR_composite|154|c|1','porcelain_std|154|c|1','SiR_composite|154|c|1'};
ctit  = {'SiR 34.5 kV','SiR 154 kV','Porcelain 154 kV','SiR 154 kV | ESDD 0.1, NSDD 0.2 fixed'};
ESP   = {Eall, Eall, Eall, Ecnd};
base  = {struct(), struct(), struct(), struct('ESDD',0.1,'NSDD',0.2)};
SE = cell(1,numel(cases));
for c = 1:numel(cases)
    P = C(strcmp(keys,cases{c})).P;
    st = min(1 + 0.5*(min(P.E_seg_kVcm, P.Emax_kVcm)/4.2).^2, 5);
    E = ESP{c};
    f = @(U) eval_env(U, P, E, prm0, st, base{c});
    tic; SE{c} = sobol_indices(f, numel(E), N_env, 11+c);
    fprintf('External-condition Sobol %-40s: %d evaluations, %.0f s\n', ctit{c}, N_env*(numel(E)+2), toc);
    write_idx(fullfile(od, sprintf('sobol_env_%d.csv', c)), {E.label}, SE{c});
end

% ---- B) model parameters ---------------------------------------------------
Pp = parspec();
P = C(strcmp(keys,'SiR_composite|154|c|1')).P;
st = min(1 + 0.5*(min(P.E_seg_kVcm, P.Emax_kVcm)/4.2).^2, 5);
R = refscen();
SP = cell(1,numel(R));  TOR = cell(1,numel(R));  U50n = zeros(1,numel(R));
for q = 1:numel(R)
    env = R(q).env;  env.stress = st;
    U50n(q) = simulate_flashover(P, env, prm0).U50_kV;
    f = @(U) eval_prm(U, P, Pp, env, prm0);
    tic; SP{q} = sobol_indices(f, numel(Pp), N_prm, 31+q);
    fprintf('Parameter Sobol %s: %d evaluations, %.0f s (nominal U50 %.1f kV)\n', ...
        R(q).name, N_prm*(numel(Pp)+2), toc, U50n(q));
    write_idx(fullfile(od, sprintf('sobol_param_%s.csv', R(q).name)), {Pp.label}, SP{q});
    % tornado
    k = numel(Pp);  tl = zeros(k,2);
    for i = 1:k
        for s = 1:2
            pr = apply_param(prm0, Pp(i).name, Pp(i).lim(s));
            tl(i,s) = simulate_flashover(P, env, pr).U50_kV/U50n(q) - 1;
        end
    end
    TOR{q} = tl;
    lim = reshape([Pp.lim],2,[])';
    writetable(table({Pp.label}', lim(:,1), lim(:,2), tl(:,1)*100, tl(:,2)*100, 'VariableNames', ...
        {'parameter','lo','hi','dU50_lo_pct','dU50_hi_pct'}), ...
        fullfile(od, sprintf('tornado_%s.csv', R(q).name)));
end

% uncertainty band (parameter Monte Carlo = Sobol A sample)
ub = zeros(numel(R), 5);
for q = 1:numel(R)
    r = 10.^SP{q}.YA / U50n(q);
    ub(q,:) = [prctile(r,[5 25 50 75 95]) ];
end
UT = array2table(ub, 'VariableNames', {'p05','p25','p50','p75','p95'}, 'RowNames', {R.name});
UT.U50_nominal_kV = U50n';
writetable(UT, fullfile(od,'uncertainty_U50.csv'), 'WriteRowNames', true);
disp(UT)

plots(fd, ESP, SE, ctit, Pp, SP, TOR, R, U50n);
save(fullfile(od,'sensitivity.mat'), 'SE','SP','TOR','ESP','Pp','R','U50n','cases','ctit');
end

% =========================================================================
function E = envspec()
E = struct('name',{},'label',{},'lo',{},'hi',{},'type',{});
add = @(E,n,l,lo,hi,t) [E struct('name',n,'label',l,'lo',lo,'hi',hi,'type',t)];
E = add(E,'ESDD','ESDD',0.01,0.5,'log');
E = add(E,'NSDD','NSDD',0.05,2,'log');
E = add(E,'TB','Top/bottom ratio T/B',0.1,1,'log');
E = add(E,'RH','Relative humidity',75,100,'lin');
E = add(E,'T','Temperature',0,35,'lin');
E = add(E,'fog','Fog',0,1,'lin');
E = add(E,'rain','Rain',0,5,'rain');
E = add(E,'kappa_rain','Rain conductivity',10,500,'log');
E = add(E,'altitude','Altitude',0,2000,'lin');
E = add(E,'years','Service age',0,30,'lin');
E = add(E,'UV','UV load',0.8,1.6,'lin');
E = add(E,'t_dep','Deposit age t_dep',1,1000,'log');
E = add(E,'t_wet','Wetting duration t_wet',0,48,'lin');
end

function Pp = parspec()
Pp = struct('name',{},'label',{},'lim',{},'type',{});
add = @(Pp,n,l,lim,t) [Pp struct('name',n,'label',l,'lim',lim,'type',t)];
Pp = add(Pp,'A','Arc constant A',[320 440],'lin');
Pp = add(Pp,'n','Arc exponent n',[0.40 0.48],'lin');
Pp = add(Pp,'c1','Conductivity coefficient c1',[330 410],'lin');
Pp = add(Pp,'beta_N','NSDD exponent beta_N',[0.30 0.60],'lin');
Pp = add(Pp,'eta_SiR','SiR wetting efficiency',[0.27 0.39],'lin');
Pp = add(Pp,'kh_gamma','k_h table exponent',[0.7 1.3],'lin');
Pp = add(Pp,'RH50','Wetting RH50',[78 86],'lin');
Pp = add(Pp,'RHs','Wetting slope RHs',[2 6],'lin');
Pp = add(Pp,'HC0','SiR HC0',[1.0 2.5],'lin');
Pp = add(Pp,'HCmax','SiR HCmax',[4.0 6.0],'lin');
Pp = add(Pp,'tau_age','Ageing tau_age',[6 24],'log');
Pp = add(Pp,'tau_tr','Transfer tau_tr',[4 16],'log');
Pp = add(Pp,'dL_wet','Temporary loss dL_wet',[0.40 0.70],'lin');
Pp = add(Pp,'tau_w','Temporary loss tau_w',[3 12],'log');
Pp = add(Pp,'m_alt','Altitude exponent m',[0.40 0.70],'lin');
Pp = add(Pp,'dry','Dry-gap coefficient',[510 690],'lin');
end

function R = refscen()
R(1).name = 'R1_fog_moderate';
R(1).env = env_defaults(struct('ESDD',0.1,'NSDD',0.2,'TB',0.5,'RH',92,'fog',0.5,'T',15, ...
    'rain',0,'altitude',1000,'years',10,'UV',1.2,'t_dep',72,'t_wet',6,'vtype','AC'));
R(2).name = 'R2_heavy_long';
R(2).env = env_defaults(struct('ESDD',0.3,'NSDD',1.0,'TB',0.3,'RH',98,'fog',1,'T',10, ...
    'rain',0,'altitude',1000,'years',20,'UV',1.2,'t_dep',24,'t_wet',24,'vtype','AC'));
end

function v = umap(u, lo, hi, type)
switch type
    case 'lin',  v = lo + u*(hi-lo);
    case 'log',  v = exp(log(lo) + u*(log(hi)-log(lo)));
    case 'rain', v = max(0, (u - 0.7)/0.3) * hi;   % 70% no rain, then 0-hi
end
end

function Y = eval_env(U, P, E, prm, st, base)
n = size(U,1);  Y = zeros(n,1);  k = numel(E);
lo = [E.lo]; hi = [E.hi]; ty = {E.type}; nm = {E.name};
base.vtype = 'AC';  base.stress = st;
parfor j = 1:n
    env = base;
    for i = 1:k
        env.(nm{i}) = umap(U(j,i), lo(i), hi(i), ty{i});
    end
    r = simulate_flashover(P, env, prm);
    Y(j) = log10(r.U50_kV);
end
end

function Y = eval_prm(U, P, Pp, env, prm0)
n = size(U,1);  Y = zeros(n,1);  k = numel(Pp);
nm = {Pp.name}; lim = reshape([Pp.lim],2,[])'; ty = {Pp.type};
parfor j = 1:n
    pr = prm0;
    for i = 1:k
        pr = apply_param(pr, nm{i}, umap(U(j,i), lim(i,1), lim(i,2), ty{i}));
    end
    r = simulate_flashover(P, env, pr);
    Y(j) = log10(r.U50_kV);
end
end


function write_idx(file, lab, S)
T = table(lab(:), S.S1(:), S.S1_ci(:,1), S.S1_ci(:,2), S.ST(:), S.ST_ci(:,1), S.ST_ci(:,2), ...
    'VariableNames', {'input','S1','S1_lo','S1_hi','ST','ST_lo','ST_hi'});
T = sortrows(T, 'ST', 'descend');
writetable(T, file);
fprintf('%s\n', file);  disp(T(1:min(8,height(T)),:));
end

function plots(fd, ESP, SE, ctit, Pp, SP, TOR, R, U50n)
% external conditions
fg = figure('Visible','off','Position',[50 50 1300 900]);
for c = 1:numel(SE)
    subplot(2,2,c);
    hbar(SE{c}, {ESP{c}.label});  title(ctit{c});
end
exportgraphics(fg, fullfile(fd,'sens_env.png'), 'Resolution',130);  close(fg);
% parameters
fg = figure('Visible','off','Position',[50 50 1100 520]);
for q = 1:numel(SP)
    subplot(1,numel(SP),q);
    hbar(SP{q}, {Pp.label});
    title(sprintf('%s (U50 = %.0f kV)', strrep(R(q).name,'_',' '), U50n(q)));
end
exportgraphics(fg, fullfile(fd,'sens_param.png'), 'Resolution',130);  close(fg);
% tornado + uncertainty
fg = figure('Visible','off','Position',[50 50 1400 500]);
for q = 1:numel(TOR)
    subplot(1,3,q);
    t = TOR{q}*100;  [~,o] = sort(max(abs(t),[],2));
    barh(t(o,:), 'grouped');
    set(gca,'YTick',1:numel(o),'YTickLabel',{Pp(o).label},'FontSize',8,'TickLabelInterpreter','none');
    xlabel('\DeltaU50 [%]'); legend({'lower bound','upper bound'},'Location','southeast');
    title(['Tornado: ' strrep(R(q).name,'_',' ')]); grid on
end
subplot(1,3,3); hold on
for q = 1:numel(SP)
    histogram(10.^SP{q}.YA / U50n(q), 40, 'Normalization','pdf', 'DisplayStyle','stairs','LineWidth',1.4);
end
xline(1,'k--'); xlabel('U50 / U50_{nominal}'); ylabel('probability density');
legend(strrep({R.name},'_',' '),'Location','northeast'); grid on
title('Propagation of parameter uncertainty to U50')
exportgraphics(fg, fullfile(fd,'sens_tornado_uncertainty.png'), 'Resolution',130);  close(fg);
end

function hbar(S, lab)
[~,o] = sort(S.ST);
b = barh([S.S1(o)' S.ST(o)']);  hold on
y = (1:numel(o))';
off = [b(1).XEndPoints(:) b(2).XEndPoints(:)];
x1 = S.S1(o)';  xT = S.ST(o)';
errorbar(x1, off(:,1), x1-S.S1_ci(o,1), S.S1_ci(o,2)-x1, 'horizontal','k.','CapSize',2);
errorbar(xT, off(:,2), xT-S.ST_ci(o,1), S.ST_ci(o,2)-xT, 'horizontal','k.','CapSize',2);
set(gca,'YTick',y,'YTickLabel',lab(o),'FontSize',8,'TickLabelInterpreter','none'); xlim([0 1]); grid on
legend({'S_1 (first order)','S_T (total)'},'Location','southeast','FontSize',7);
end
