function out = critical_flashover(P, sig, vtype, prm, altitude)
%CRITICAL_FLASHOVER Critical pollution flashover voltage (U50) from the generalized
%   Obenaus/Rizk model. The pollution layer resistance is discrete and
%   non-uniform (radius and conductivity vary along the creepage path).
%
%   Series circuit: arc (length l = kappa*x) + remaining pollution layer R_p(x)
%     V = A*l*I^(-n) + R_p(x)*I
%   DC : the arc is sustained only if V >= min_I(...):
%        V_ob(x) = (n+1)/n * R_p * (n*A*l/R_p)^(1/(n+1))
%   AC : additionally a reignition condition at every current zero (peak values):
%        V_m >= K*l / I_m^b ,  I_m ~ V_m / R_p  ->  V_re(x) = (K*l*R_p^b)^(1/(1+b))
%   Critical voltage: for the arc to be able to propagate along the whole creepage path
%        V_c = max_x max(V_ob, V_re)   (the arc can start from either electrode,
%                                       worst case = the smaller one is chosen)
%   Arc-root constriction resistance (Wilkins 1969; K term in Topalis et al. 2001),
%   added to R_p(x) if prm.arc.root = true:
%        R_c(x,I) = ln(pi*r(x)/R_a) / (pi*sigma(x)) * min(1, (L-x)/(pi*r(x)))
%        R_a = sqrt(I/(1.45*pi))  [cm]  (arc-root radius)
%   In that case min_I is found numerically (logarithmic current grid).
%   Altitude: U = U0 * (P/P0)^m
%
%   Input: P profile, sig [S] segment conductance, vtype 'AC'|'DC'
%   Output (kV): U50 (rms for AC), Vc_peak, x_crit/L, I_crit [A], R_total [Ohm]

if nargin < 5 || isempty(altitude), altitude = 0; end
Rseg = P.dl ./ (2*pi*P.r .* sig);
Rtot = sum(Rseg);

c = prm.arc.(upper(vtype));
if strcmpi(vtype,'AC')
    switch lower(c.reignition)
        case 'rizk',     K = c.K_rizk; b = c.b_rizk;
        case 'claverie', K = c.K_clav; b = c.b_clav;
        otherwise,       K = []; b = [];
    end
else
    K = []; b = [];
end

root = isfield(prm.arc,'root') && prm.arc.root;
[Vf, kf, If] = scan(P.dl, Rseg, P.r, sig, P.kappa, c.A, c.n, K, b, root);
[Vr, kr, Ir] = scan(flipud(P.dl), flipud(Rseg), flipud(P.r), flipud(sig), P.kappa, c.A, c.n, K, b, root);
if Vf <= Vr
    Vc = Vf; xc = kf; Ic = If;
else
    Vc = Vr; xc = kr; Ic = Ir;
end

% altitude correction
Pk  = pressure_from_altitude(altitude);
m   = prm.mat.(P.material).m_alt;
fal = (Pk/prm.atm.P0_kPa)^m;
Vc  = Vc*fal;

out.Vc_peak_kV = Vc/1e3;
if strcmpi(vtype,'AC')
    out.U50_kV = Vc/sqrt(2)/1e3;       % rms
else
    out.U50_kV = Vc/1e3;
end
out.x_crit   = xc;                     % critical arc length / creepage distance
out.I_crit_A = Ic;
out.R_total  = Rtot;
out.f_alt    = fal;
out.E_creep_kVm = out.U50_kV/(P.L_creep/100);   % stress per unit creepage distance
out.E_arc_kVm   = out.U50_kV/(P.L_arc/100);     % per arcing distance
end

function [Vc, xfrac, Ic] = scan(dl, R, r, sg, kap, A, n, K, b, root)
x    = cumsum(dl);
Rrem = sum(R) - cumsum(R);
idx  = 1:numel(x)-1;                    % R_p = 0 at the last node
L = sum(dl);
x = x(idx); Rrem = Rrem(idx);
l = kap*x;
if ~root
    Is  = (n*A*l./Rrem).^(1/(n+1));
    Vob = (n+1)/n .* Rrem .* Is;
else
    % radius and conductivity of the next segment (where the arc root is located)
    rl = r(idx+1);  sl = sg(idx+1);
    Ig = logspace(-3, 1.5, 140);                       % [A]
    Ra = sqrt(Ig/(1.45*pi));                           % [cm]
    damp = min(1, (L - x)./(pi*rl));
    Rc = log(max(pi*rl./Ra, 1)) ./ (pi*sl) .* damp;    % N x nI
    V  = A*l.*Ig.^(-n) + (Rrem + Rc).*Ig;
    [Vob, j] = min(V, [], 2);
    Is = Ig(j).';
end
if isempty(K)
    V = Vob;
else
    Vre = (K*l.*Rrem.^b).^(1/(1+b));
    V = max(Vob, Vre);
end
[Vc, k] = max(V);
xfrac = x(k)/L;
Ic = Is(k);
if ~isempty(K)
    Ic = max(Ic, Vc/Rrem(k));
end
end
