function [HC, info] = hydrophobicity_state(material, env, prm)
%HYDROPHOBICITY_STATE Computes the effective hydrophobicity class (STRI HC1..HC7).
%
%   Three mechanisms are applied in sequence:
%   1) Permanent ageing (UV, electrical stress, years):
%        HC_p = HC0 + (HCmax-HC0) * (1 - exp(-years*UV*stress/tau_age))
%   2) Hydrophobicity transfer (migration of low-molecular-weight chains in
%      silicone into the pollution layer). Fresh deposit is hydrophilic (HC7):
%        HC_t = HC_p + (7-HC_p) * exp(-t_dep/tau_tr_eff),
%        tau_tr_eff = tau_tr*(1 + NSDD/0.2)   (thick layer -> slow transfer)
%   3) Temporary loss under continuous wetting:
%        HC = HC_t + (7-HC_t) * dL_wet * (1 - exp(-t_wet/tau_w))
%
%   For porcelain and glass HC = 7 (hydrophilic).
%   env.stress may be a scalar or a segment vector (local field from FEM):
%   in that case HC varies along the creepage path (the HV end ages faster).

m = prm.mat.(material);
info = struct();
if isfield(env,'HC_override') && ~isempty(env.HC_override)
    % Measured HC (e.g. from an image classifier, Module D) is used directly
    HC = min(max(env.HC_override, 1), 7) .* ones(size(env.stress));
    info.HC_perm = HC; info.HC_layer = HC; return
end
if ~m.polymer
    HC = 7*ones(size(env.stress)); info.HC_perm = HC; info.HC_layer = HC; return
end

age = env.years .* env.UV .* env.stress;
HC_p = m.HC0 + (m.HCmax - m.HC0) .* (1 - exp(-age ./ m.tau_age));

if isinf(m.tau_tr)
    % No transfer (EPDM): the pollution layer does not gain hydrophobicity;
    % only in a very thin layer (low NSDD) is the surface effect partially felt
    thin = exp(-env.NSDD/0.05);
    HC_t = HC_p + (7 - HC_p) .* (1 - thin);
else
    tau = m.tau_tr .* (1 + env.NSDD/0.2);
    HC_t = HC_p + (7 - HC_p) .* exp(-env.t_dep ./ tau);
end

HC = HC_t + (7 - HC_t) .* m.dL_wet .* (1 - exp(-env.t_wet ./ m.tau_w));
HC = min(max(HC, 1), 7);
info.HC_perm = HC_p;  info.HC_layer = HC_t;
end
