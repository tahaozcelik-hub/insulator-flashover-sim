function out = dynamic_flashover(P, sig, U, vtype, prm, o)
%DYNAMIC_FLASHOVER Time-domain dynamic dry-band arc model.
%
%   Circuit: source -> arc (Mayr conductance g) -> remaining pollution layer R_p(x)
%       i = v(t) / (1/g + R_p(x))
%   Mayr arc equation:   dg/dt = (G_s - g)/tau,   G_s = |i|^(n+1) / (A*l)
%   Arc propagation (Hampton criterion with mean field, E_p > E_arc):
%       dx/dt = mu*(E_p - E_arc),  E_p = |i|*R_p(x)/(L-x),  E_arc = A*|i|^(-n)
%       (identical to the classical Hampton criterion for a uniform layer)
%   AC: the arc extinguishes at current zero; if the reignition condition |v| >= K*l/I_m^b
%       is not met, the arc is fully extinguished at the end of the half cycle and
%       returns to the dry-band width (x0); a new arc forms when |v| >= E_db*x0.
%   DC: the arc extinguishes when |i| < I_ext.
%   Flashover: x >= (1-eps)*L
%
%   U : applied voltage (AC rms or DC) [kV]
%   o : options (f, dt, t_end, x0, mu, tau, E_db, I_ext, start, decim)
%   Dry-band formation: if o.I_db > 0, when the resistive peak current before dry-band
%       formation V_pk / R_total < I_db, no dry band forms; the current is a pure
%       resistive sinusoid (fast path). Otherwise the dry-band arc dynamics are run.
%   Output: t, i, x, alive (decimated), flashover, t_fo, Im_max, n_ign
%          (total number of ignitions + reignitions), dry_band

if nargin < 6, o = struct(); end
o = fill_defaults(o);
c = prm.arc.(upper(vtype));
if strcmpi(vtype,'AC')
    switch lower(c.reignition)
        case 'rizk',     K = c.K_rizk; b = c.b_rizk;
        otherwise,       K = c.K_clav; b = c.b_clav;   % 'none' / 'claverie'
    end
    if isfield(o,'K'), K = o.K; end
end
A = c.A; n = c.n;

dl = P.dl; R = P.dl ./ (2*pi*P.r .* sig); rr = P.r; ss = sig;
if strcmpi(o.start,'gnd'), dl = flipud(dl); R = flipud(R); rr = flipud(rr); ss = flipud(ss); end
root = isfield(prm.arc,'root') && prm.arc.root;
X  = [0; cumsum(dl)];  CR = [0; cumsum(R)];
rp = R ./ dl;                 % [Ohm/cm]
L  = X(end); Rtot = CR(end);
kap = P.kappa;

if strcmpi(vtype,'AC'), Vpk = sqrt(2)*U*1e3; else, Vpk = U*1e3; end
w  = 2*pi*o.f;
Ns = round(o.t_end/o.dt);
nd = floor(Ns/o.decim);
tt = zeros(nd,1); ii = tt; xx = tt; aa = false(nd,1); kd = 0; n_ign = 0;

% --- fast path: no dry band forms -> purely resistive current ---------------
if Vpk/Rtot < o.I_db
    tt = (1:nd)'*o.dt*o.decim;
    if strcmpi(vtype,'AC'), ii = Vpk*sin(w*tt)/Rtot; else, ii = Vpk/Rtot*ones(nd,1); end
    out = struct('t',tt,'i',ii,'x',zeros(nd,1),'alive',aa,'flashover',false, ...
        't_fo',NaN,'Im_max',Vpk/Rtot,'L',L,'R_total',Rtot,'n_ign',0,'dry_band',false);
    return
end

x = o.x0; k = 1; alive = false; g = 0;
waiting = false; Im = 0; Ihalf = 0;
fo = false; t_fo = NaN; vprev = 0; Im_max = 0; t_ign = 0; ai_prev = 1e-3;

for s = 1:Ns
    t = s*o.dt;
    if strcmpi(vtype,'AC'), v = Vpk*sin(w*t); else, v = Vpk; end
    while k < numel(rp) && X(k+1) <= x, k = k + 1; end
    Rp = Rtot - (CR(k) + (x - X(k))*rp(k));
    l  = kap*x;

    % --- current zero / half-cycle transition (AC) ------------------------------
    if strcmpi(vtype,'AC') && sign(v) ~= sign(vprev) && vprev ~= 0
        if alive
            alive = false; waiting = true; Im = Ihalf;
        elseif waiting
            waiting = false; x = o.x0; k = 1;      % failed to reignite -> extinguished
        end
        Ihalf = 0;
    end
    vprev = v;

    % --- ignition / reignition -----------------------------------------------
    if ~alive
        if waiting && abs(v) >= K*l/max(Im,1e-4)^b
            alive = true; waiting = false; n_ign = n_ign + 1;
            g = max(Im,1e-3)^(n+1)/(A*l);
        elseif ~waiting && abs(v) >= o.E_db*o.x0
            alive = true; x = max(x, o.x0); n_ign = n_ign + 1;
            g = 1/max(Rp, 1);          % new arc: starts with R_arc ~ R_p
            t_ign = t;
        end
    end

    if alive
        Rc = 0;
        if root   % arc-root constriction resistance (with previous-step current)
            kk = min(k+1, numel(rr));
            Ra = sqrt(max(ai_prev,1e-3)/(1.45*pi));
            Rc = log(max(pi*rr(kk)/Ra,1))/(pi*ss(kk)) * min(1,(L-x)/(pi*rr(kk)));
        end
        i  = v/(1/g + Rp + Rc);
        ai = abs(i);
        Gs = ai^(n+1)/(A*l);
        g  = g + o.dt*(Gs - g)/o.tau;
        g  = max(g, 1e-12);
        Ep = ai*Rp/max(L - x, 1e-3);  Ea = A*max(ai,1e-6)^(-n);   % mean field over the remaining layer
        if Ep > Ea
            x = x + o.mu*(Ep - Ea)*o.dt;
        end
        Ihalf = max(Ihalf, ai);  ai_prev = ai;
        if strcmpi(vtype,'DC') && ai < o.I_ext && (t - t_ign) > 10*o.tau
            alive = false; x = o.x0; k = 1;
        end
    else
        i = v/(Rp + o.R_db);   % negligible capacitive/resistive current through the dry band
    end
    Im_max = max(Im_max, abs(i));

    if mod(s, o.decim) == 0 && kd < nd
        kd = kd + 1; tt(kd) = t; ii(kd) = i; xx(kd) = x; aa(kd) = alive;
    end
    if x >= (1 - o.eps_fo)*L
        fo = true; t_fo = t; break
    end
end

out = struct('t',tt(1:kd),'i',ii(1:kd),'x',xx(1:kd),'alive',aa(1:kd),'flashover',fo, ...
    't_fo',t_fo,'Im_max',Im_max,'L',L,'R_total',Rtot,'n_ign',n_ign,'dry_band',true);
end

function o = fill_defaults(o)
d = struct('f',50,'dt',2e-5,'t_end',1.0,'x0',1.0,'mu',25,'tau',2e-4, ...
    'E_db',3e3,'I_ext',5e-3,'R_db',1e8,'start','hv','decim',5,'eps_fo',0.02, ...
    'I_db',0);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o,f{k}) || isempty(o.(f{k})), o.(f{k}) = d.(f{k}); end
end
end
