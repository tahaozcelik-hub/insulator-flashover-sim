function res = simulate_flashover(P, env, prm)
%SIMULATE_FLASHOVER Runs the whole chain for a single scenario:
%   environment -> pollution layer conductivity -> critical flashover voltage
%   -> safety margin and flashover probability with respect to service voltage.

env = env_defaults(env);
[sig, li] = layer_conductivity(P, env, prm);
fo = critical_flashover(P, sig, env.vtype, prm, env.altitude);

% Upper limit: clean-air gap flashover voltage (dry / wet under rain).
% Approximate IEC 60071 gap curve: U_dry [kV rms] = 600*L/(1+0.25*L), L = arcing
% distance [m]; factor 0.8 under rain; 1.3 x AC rms for DC. Altitude correction
% (m = 1.0 for a dry gap) is applied.
Lm = P.L_arc/100;
Uc = 600;  if isfield(prm,'dry'), Uc = prm.dry.U_coef; end
Ud = Uc*Lm/(1 + 0.25*Lm);
if env.rain > 0.5, Ud = 0.8*Ud; end
if strcmpi(env.vtype,'DC'), Ud = 1.3*Ud; end
Ud = Ud * pressure_from_altitude(env.altitude)/prm.atm.P0_kPa;
fo.U_pollution_kV = fo.U50_kV;
fo.dry_limited = fo.U50_kV > Ud;
fo.U50_kV = min(fo.U50_kV, Ud);
fo.E_creep_kVm = fo.U50_kV/(P.L_creep/100);
fo.E_arc_kVm   = fo.U50_kV/(P.L_arc/100);

% service voltage (phase-to-ground). The same pole-to-ground value is used for DC.
Vs = P.Um_kV/sqrt(3);
res = fo;
res.U_dry_kV  = Ud;
res.HC        = li.HC;
res.HC_perm   = li.HC_perm;
res.k_h       = li.k_h;
res.w_top     = li.w_top;
res.w_bot     = li.w_bot;
res.sigma_uS  = li.sigma_mean_uS;
res.I_leak_mA = 1e3 * Vs*1e3 / li.R_total;          % leakage current before dry-band formation
res.V_service_kV = Vs;
res.margin    = fo.U50_kV / Vs;                      % safety ratio
res.P_fo      = normcdf_local((Vs - fo.U50_kV)/(prm.stat.sigma_rel*fo.U50_kV));
end

function p = normcdf_local(z)
p = 0.5*erfc(-z/sqrt(2));
end
