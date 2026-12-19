function [sig, info] = layer_conductivity(P, env, prm)
%LAYER_CONDUCTIVITY Pollution layer surface conductance [S] of the creepage path segments.
%
%   sigma_i = sigma_T(ESDD_i) * w_i * g_N * k_h * eta_wet  +  sigma_rain,i
%
%   sigma_20,sat [uS] = c1*ESDD + c0                (fully wetted layer, 20 C)
%   sigma_T          = sigma_20 / (1 - b(T)*(T-20))  (IEC 60507 temperature correction)
%   w_i   : degree of wetting (relative humidity, fog, rain; top/bottom surfaces separate)
%   g_N   : effect of non-soluble deposit (NSDD)
%   k_h   : hydrophobicity (HC) reduction factor
%   Top-surface deposit is washed by rain; bottom surfaces are sheltered from rain.

env = env_defaults(env);
z   = P.zone;

% --- deposit distribution (top/bottom ratio) -----------------------------
TB = max(env.TB, 1e-3);
E_top = 2*env.ESDD*TB/(1+TB);
E_bot = 2*env.ESDD/(1+TB);
wash  = exp(-prm.wet.k_wash*env.rain);
if isfield(env,'wash_state') && env.wash_state
    wash = 1;      % in the time series, washing is handled in the deposit state variable
end
E_seg = zeros(size(z));
E_seg(z==1) = E_top*wash;
E_seg(z==2) = E_bot;
E_seg(z==3) = env.ESDD*sqrt(wash);          % core: partially sheltered

% --- degree of wetting ---------------------------------------------------
w_RH  = 1./(1 + exp(-(env.RH - prm.wet.RH50)/prm.wet.RHs));
w_fog = min(max(env.fog,0),1);
w_rt  = 1 - exp(-prm.wet.k_rain*env.rain);              % top-surface rain
w_rb  = prm.wet.bottom_rain_share*w_rt;                 % bottom-surface rain
w_top = 1 - (1-w_RH)*(1-w_fog)*(1-w_rt);
w_bot = 1 - (1-w_RH)*(1-w_fog)*(1-w_rb);
w_seg = zeros(size(z));
w_seg(z==1) = w_top;  w_seg(z==2) = w_bot;  w_seg(z==3) = 0.5*(w_top+w_bot);
wr_seg = zeros(size(z));
wr_seg(z==1) = w_rt;  wr_seg(z==2) = w_rb;  wr_seg(z==3) = 0.5*(w_rt+w_rb);

% --- temperature -----------------------------------------------------------
th = min(max(env.T, 1), 40);
b  = -3.200e-8*th^3 + 1.032e-5*th^2 - 8.272e-4*th + 3.544e-2;   % IEC 60507
fT = 1/(1 - b*(th-20));

% --- NSDD and hydrophobicity ---------------------------------------------
gN = (max(env.NSDD, prm.layer.NSDD_min)/prm.layer.NSDD_ref)^prm.layer.beta_N;
[HC, hinfo] = hydrophobicity_state(P.material, env, prm);
kh = interp1(prm.hc.table_HC, prm.hc.table_k, HC);

% --- conductivity ----------------------------------------------------------
s20  = (prm.layer.c1*E_seg + prm.layer.c0)*1e-6;               % [S]
eta  = prm.layer.eta_wet * prm.layer.eta_mat.(P.material);
sig  = s20 * fT .* w_seg * gN .* kh * eta;
s_rain = env.kappa_rain*1e-4 * prm.wet.film_um*1e-6 * fT;      % [S]
sig  = sig + s_rain .* wr_seg .* kh;
sig  = max(sig, 1e-12);

wl = P.dl/sum(P.dl);   % creepage-weighted averages (HC may vary per segment)
info = struct('HC',sum(wl.*HC),'HC_max',max(HC),'HC_perm',sum(wl.*hinfo.HC_perm), ...
    'k_h',sum(wl.*kh),'w_top',w_top, ...
    'w_bot',w_bot,'fT',fT,'gN',gN, ...
    'sigma_mean_uS', 1e6*sum(sig.*P.dl)/sum(P.dl), ...
    'R_total', sum(P.dl./(2*pi*P.r.*sig)));
end
