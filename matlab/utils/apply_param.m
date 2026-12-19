function prm = apply_param(prm, name, v)
%APPLY_PARAM Writes a model parameter into the prm struct by name
%   (shared by the sensitivity analysis and Bayesian calibration).
switch name
    case 'A',         prm.arc.AC.A = v;
    case 'n',         prm.arc.AC.n = v;
    case 'c1',        prm.layer.c1 = v;
    case 'beta_N',    prm.layer.beta_N = v;
    case 'eta_SiR',   prm.layer.eta_mat.SiR = v;  prm.layer.eta_mat.EPDM = v;
    case 'kh_gamma',  prm.hc.table_k = [0.15 0.20 0.28 0.38 0.52 0.75 1.00].^v;
    case 'RH50',      prm.wet.RH50 = v;
    case 'RHs',       prm.wet.RHs = v;
    case 'HC0',       prm.mat.SiR.HC0 = v;
    case 'HCmax',     prm.mat.SiR.HCmax = v;
    case 'tau_age',   prm.mat.SiR.tau_age = v;
    case 'tau_tr',    prm.mat.SiR.tau_tr = v;
    case 'dL_wet',    prm.mat.SiR.dL_wet = v;
    case 'tau_w',     prm.mat.SiR.tau_w = v;
    case 'm_alt',     prm.mat.SiR.m_alt = v;
    case 'dry',       prm.dry.U_coef = v;
    otherwise, error('Unknown parameter %s', name);
end
end
