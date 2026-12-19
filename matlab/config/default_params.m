function prm = default_params()
%DEFAULT_PARAMS All physical constants and calibration coefficients of the model.
%   All constants are kept in one place; calibration and sensitivity analyses
%   operate on this structure. Units: length [cm], current [A], voltage [V],
%   resistance [Ohm], surface conductance [S], ESDD/NSDD [mg/cm^2].

%% --- Arc model (Obenaus / Topalis / Rizk / Claverie) ------------------
% Static arc characteristic: E_arc = A * I^(-n)   [V/cm]
% CALIBRATED VALUES (analysis/calibrate_model.m, including arc-root resistance):
% AC: fit to Topalis et al. (2001) porcelain disc data -> A = 378.7, n = 0.439
%     (literature range A = 50-400, n = 0.3-1; 360 / 0.59 for NaCl)
% DC: n = 0.52 (negative polarity, Zhang et al. 2010); A chosen so that
%     DC/AC(rms) = 0.9 -> A = 183.1
prm.arc.AC.A = 378.7;   prm.arc.AC.n = 0.439;
prm.arc.DC.A = 183.1;   prm.arc.DC.n = 0.52;
% AC reignition condition (optional in the static model, used in the dynamic model)
%   V_m >= K * x / I_m^b   [V tepe, cm, A]
%   'none'     : Obenaus criterion only (Topalis calibration, default)
%   'rizk'     : K = 571, b = 2/3  -> equivalent to Vc = 23 * L * rp^0.4
%   'claverie' : K = 800, b = 0.5
prm.arc.AC.reignition = 'none';
prm.arc.AC.K_rizk = 571;     prm.arc.AC.b_rizk = 2/3;
prm.arc.AC.K_clav = 800;     prm.arc.AC.b_clav = 0.5;
% AC crest / rms conversion: the Obenaus criterion is written for the peak voltage
prm.arc.AC.crest = sqrt(2);
% Arc-root constriction resistance (Wilkins / Topalis K term)
prm.arc.root = true;

%% --- Pollution layer conductivity -----------------------------------
% Fully wetted layer (20 C): sigma[uS] = c1 * ESDD + c0
prm.layer.c1 = 369.05;
prm.layer.c0 = 0.42;
% Effect of non-soluble deposit (NSDD): g_N = (NSDD/NSDD_ref)^beta_N
prm.layer.NSDD_ref = 0.1;
prm.layer.beta_N   = 0.45;   % U ~ NSDD^-(b), b = beta_N*n/(n+1) ~ 0.14
prm.layer.NSDD_min = 0.01;
% Global wetting efficiency (in fog-chamber tests the layer does not fully reach
% its theoretical saturation conductivity). Determined by calibration.
prm.layer.eta_wet = 1.0;
% Material-specific wetting efficiency factor (glass surface; by calibration)
% CALIBRATED: glass = 10% higher U50 than porcelain of the same geometry (Yang et al. 2019);
% polymer = SiR 154 kV, ESDD 0.2 / NSDD 1.0, 92 kV/m on a hydrophilic (HC7) surface (Nan et al. 2021, 84-97)
% (2026-12-03 recalibration: the old value mistakenly pushed the 0.555 target to HC~5.5)
prm.layer.eta_mat = struct('porcelain',1.0,'glass',0.743,'SiR',0.331,'EPDM',0.331);

%% --- Wetting model ----------------------------------------------------
prm.wet.RH50   = 82;     % [%] relative humidity at which the degree of wetting is 0.5
prm.wet.RHs    = 4;      % [%] logistic slope
prm.wet.k_rain = 1.5;    % [1/(mm/h)] rain wetting coefficient of the top surface
prm.wet.k_wash = 0.25;   % [1/(mm/h)] rain washing coefficient of the top-surface deposit
prm.wet.film_um = 50;    % [um] rain water film thickness
prm.wet.bottom_rain_share = 0.15; % share of the bottom surfaces wetted by rain

%% --- Hydrophobicity (STRI HC1..HC7) -> conductivity reduction ----------------
prm.hc.table_HC = 1:7;
prm.hc.table_k  = [0.15 0.20 0.28 0.38 0.52 0.75 1.00];  % HC5-6: +13-21% U50 (Nan 2021)

%% --- Material parameters --------------------------------------------
% HC0: new material, HCmax: end of permanent ageing, tau_age [years],
% tau_tr: hydrophobicity transfer [h], dL_wet: fraction of temporary loss under
% continuous wetting, tau_w: temporary-loss time constant [h], m_alt: altitude exponent
prm.mat.SiR       = struct('HC0',1.5,'HCmax',5.0,'tau_age',12,'tau_tr',8,  'dL_wet',0.55,'tau_w',6,'m_alt',0.55,'polymer',true);
prm.mat.EPDM      = struct('HC0',2.5,'HCmax',6.5,'tau_age',3, 'tau_tr',Inf,'dL_wet',0.80,'tau_w',2,'m_alt',0.55,'polymer',true);
prm.mat.porcelain = struct('HC0',7,  'HCmax',7,  'tau_age',Inf,'tau_tr',Inf,'dL_wet',0,  'tau_w',1,'m_alt',0.56,'polymer',false);
prm.mat.glass     = struct('HC0',7,  'HCmax',7,  'tau_age',Inf,'tau_tr',Inf,'dL_wet',0,  'tau_w',1,'m_alt',0.56,'polymer',false);

%% --- Upper limit from the clean-air gap -----------------------------------
% U_dry [kV rms] = U_coef * L / (1 + 0.25 L), L = arcing distance [m]
prm.dry.U_coef = 600;

%% --- Atmosphere -----------------------------------------------------------
prm.atm.P0_kPa = 101.325;

%% --- Numerical ------------------------------------------------------------
prm.num.dl_max = 0.5;   % [cm] creepage path discretization step

%% --- Leakage current (time-series module) -----------------------------------
% Dry-band formation threshold: if the resistive peak current before dry-band
% formation is below this value, no dry-band arc forms on the surface (insufficient Joule heating).
prm.leak.I_db = 5e-3;    % [A peak]

%% --- Statistics -------------------------------------------------------------
prm.stat.sigma_rel = 0.08;  % relative standard deviation of U50 (polluted insulator)
end
