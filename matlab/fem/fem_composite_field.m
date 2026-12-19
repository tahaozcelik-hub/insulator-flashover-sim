function F = fem_composite_field(P, o)
%FEM_COMPOSITE_FIELD Axisymmetric electrostatic field solution of a composite insulator
%   (PDE Toolbox, clean-dry surface).
%
%   Equation (axisymmetry in the r-z plane):
%       -div( r * eps_r(r,z) * grad V ) = 0
%   Boundaries: HV fitting + conductor (V = 1), ground fitting and cross-arm plane
%   (top boundary, V = 0), other outer boundaries Neumann.
%   Optional corona ring (torus at the HV end, V = 1).
%
%   o.eps_ins   housing relative permittivity (SiR ~4.3, EPDM ~3.0)
%   o.ring      true -> HV corona ring
%   o.ring_R, o.ring_a, o.ring_z  ring radius, tube radius, z position [cm]
%   o.Hmax, o.Hedge  mesh sizes [cm]
%
%   Output: F.s (creepage coordinate, cm), F.E (surface field magnitude, V/cm
%   per 1 V applied), F.Emax_kVcm (at service voltage, rms), F.stress
%   (Emax / E_ref, E_ref = 4.2 kV/cm EPRI housing criterion), F.model, F.results

if nargin < 2, o = struct(); end
o = fill_defaults(o, P);

rc = P.rc;  La = P.L_arc;
rf = rc + 0.6;                       % fitting radius
Zb = max(60, 0.6*La);  Rb = max(80, 0.8*La);
z0 = -Zb;  z1 = La + Zb;

% --- geometry -----------------------------------------------------------
rz  = P.rz;                          % (rc,0) ... (rc,La)
ins = [0 0; rz; 0 La];
ins = unique_consecutive(ins);
nI  = size(ins,1);
nmax = max(nI, 4);
col = @(v) [v; zeros(2+2*nmax - numel(v), 1)];

AIR = col([3; 4; 0; Rb; Rb; 0; z0; z0; z1; z1]);
INS = col([2; nI; ins(:,1); ins(:,2)]);
HVF = col([3; 4; 0; rf; rf; 0; z0; z0; 1.0; 1.0]);       % HV fitting + conductor
GNF = col([3; 4; 0; rf; rf; 0; La-1.0; La-1.0; z1; z1]);  % ground fitting + cross-arm connection
gd = [AIR INS HVF GNF];
ns = char('AIR','INS','HVF','GNF')';
sf = '(AIR+INS)-HVF-GNF';
if o.ring
    RNG = col([1; o.ring_R; o.ring_z; o.ring_a]);
    gd = [gd RNG];  ns = char('AIR','INS','HVF','GNF','RNG')';
    sf = '(AIR+INS)-HVF-GNF-RNG';
end
[dlm, ~] = decsg(gd, sf, ns);

model = createpde(1);
geometryFromEdges(model, dlm);

% --- edge classification (by midpoint) ---------------------------------
ne = size(dlm,2);
xm = zeros(ne,1); ym = xm;
for e = 1:ne
    [xm(e), ym(e)] = edge_mid(dlm(:,e));
end
tol = 1e-6;
onHV  = (xm <= rf+tol & ym <= 1.0+tol) & ~(xm < tol);
onGN  = (xm <= rf+tol & ym >= La-1.0-tol) & ~(xm < tol);
onTop = abs(ym - z1) < tol;
onRing = false(ne,1);
if o.ring
    onRing = abs(hypot(xm - o.ring_R, ym - o.ring_z) - o.ring_a) < 1e-3;
    onRing = onRing | (dlm(1,:)' == 1 & hypot(xm-o.ring_R, ym-o.ring_z) < o.ring_a*1.5);
end
eHV = find(onHV | onRing);  eGN = find((onGN | onTop) & ~(onHV|onRing));
applyBoundaryCondition(model,'dirichlet','Edge',eHV,'u',1);
applyBoundaryCondition(model,'dirichlet','Edge',eGN,'u',0);

% --- coefficients: c = r*eps_r -------------------------------------------
epsI = o.eps_ins;
cfun = @(loc,~) max(loc.x, 1e-9) .* (1 + (epsI-1)*inpolygon(loc.x, loc.y, ins(:,1), ins(:,2)));
specifyCoefficients(model,'m',0,'d',0,'c',cfun,'a',0,'f',0);

% --- mesh ----------------------------------------------------------------
eIns = find(~(onHV|onGN|onTop|onRing) & xm > tol & xm <= max(P.R_big,P.R_small)+0.5 ...
            & ym > -tol & ym < La+tol);
generateMesh(model,'Hmax',o.Hmax,'Hedge',{eIns, o.Hedge},'GeometricOrder','quadratic');
R = solvepde(model);

% --- field along the surface (air side, small offset in the normal direction) -----
[sp, rr, zz] = surface_points(P, o.offset);
[gx, gy] = evaluateGradient(R, rr, zz);
E = hypot(gx, gy);
ok = ~isnan(E);
F.s = sp(ok);  F.E = E(ok);
Vs = P.Um_kV/sqrt(3);
% To exclude the numerical singularity at the fitting corners, values are evaluated
% beyond 1 cm from both ends (EPRI: 0.5 mm from the housing surface).
inner = F.s >= 1.0 & F.s <= P.L_creep - 1.0;
F.Emax_kVcm = max(F.E(inner))*Vs;                   % [kV/cm] rms
nHV = inner & F.s <= 0.1*P.L_creep;
F.Emax_HV_kVcm = max(F.E(nHV))*Vs;
F.Emean_kVcm = Vs/(P.L_creep);                      % mean creepage stress
F.stress = F.Emax_kVcm / o.E_ref;
F.model = model;  F.results = R;  F.opts = o;
end

% ------------------------------------------------------------------------
function [xm, ym] = edge_mid(c)
if c(1) == 1
    % circular arc: arc midpoint
    xc = c(8); yc = c(9); r = c(10);
    a1 = atan2(c(4)-yc, c(2)-xc); a2 = atan2(c(5)-yc, c(3)-xc);
    if a2 < a1, a2 = a2 + 2*pi; end
    am = 0.5*(a1+a2);  xm = xc + r*cos(am);  ym = yc + r*sin(am);
else
    xm = 0.5*(c(2)+c(3));  ym = 0.5*(c(4)+c(5));
end
end

function [s, r, z] = surface_points(P, off)
% Points on the creepage polygon, offset by 'off' in the outward normal direction
rz = P.rz;  s = []; r = []; z = []; acc = 0;
for k = 1:size(rz,1)-1
    p1 = rz(k,:); p2 = rz(k+1,:);  L = norm(p2-p1);
    if L == 0, continue, end
    t  = (p2-p1)/L;  nrm = [t(2) -t(1)];          % to the right of the path (outward)
    m  = max(2, ceil(L/0.2));
    u  = ((1:m)'-0.5)/m;
    pts = p1 + u*(p2-p1) + off*nrm;
    s = [s; acc + u*L];  r = [r; pts(:,1)];  z = [z; pts(:,2)]; %#ok<AGROW>
    acc = acc + L;
end
end

function A = unique_consecutive(A)
d = [true; any(abs(diff(A)) > 1e-9, 2)];
A = A(d,:);
end

function o = fill_defaults(o, P)
mat = 'SiR'; if isfield(P,'material'), mat = P.material; end
epsd = struct('SiR',4.3,'EPDM',3.0);
d = struct('eps_ins',epsd.(mat),'ring',false,'ring_R',max(15,P.R_big+8), ...
    'ring_a',2.5,'ring_z',8,'Hmax',max(8,P.L_arc/25),'Hedge',0.4, ...
    'offset',0.05,'E_ref',4.2);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o,f{k}) || isempty(o.(f{k})), o.(f{k}) = d.(f{k}); end
end
end
