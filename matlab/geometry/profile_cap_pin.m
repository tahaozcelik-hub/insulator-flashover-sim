function P = profile_cap_pin(o, dl_max)
%PROFILE_CAP_PIN Profile of a porcelain/glass cap-and-pin disc string.
%   o: struct
%     .name, .material ('porcelain'|'glass'), .n_units (number of discs)
%     .D        disc diameter [cm]          .H        disc pitch [cm]
%     .L_disc   creepage distance per disc (catalog) [cm]
%     .n_ribs   number of underside ribs
%     .r_pin, .r_neck, .r_cap  pin exit, neck and cap rim radii [cm]
%   Creepage path on each disc: pin -> underside (ribs) -> rim -> top surface -> cap.
%   The metal cap/pin between discs does not contribute to the creepage path (zone = 0).
%   The rib depth is solved so that the catalog creepage distance is met exactly.

if nargin < 2, dl_max = 0.5; end
o = fill_defaults(o);
R = o.D/2;

% Rib depth d: creepage = C0 + 2*n_ribs*d
[~, C0] = disc_polyline(o, R, 0);
nr = o.n_ribs;
d  = (o.L_disc - C0)/(2*max(nr,1));
while nr > 0 && d < 0.4
    nr = nr - 1;  o.n_ribs = nr;
    [~, C0] = disc_polyline(o, R, 0);
    d = (o.L_disc - C0)/(2*max(nr,1));
end
d = max(d, 0);
[pts1, ~, zon1] = disc_polyline(o, R, d);

% --- string --------------------------------------------------------------
rz = []; zone = []; uoe = [];
for u = 1:o.n_units
    p = pts1;  p(:,2) = p(:,2) + (u-1)*o.H;
    if u > 1
        zone = [zone; 0];  uoe = [uoe; u];     %#ok<AGROW> metal: previous cap -> this pin
    end
    rz   = [rz; p];                            %#ok<AGROW>
    zone = [zone; zon1];                       %#ok<AGROW>
    uoe  = [uoe; repmat(u, numel(zon1), 1)];   %#ok<AGROW>
end

% Rib bridging: ratio of the gap between ribs to the depth
if nr > 0
    gap = (R - 1.0 - o.r_neck)/(nr+1) - o.w_rib;
    kap = min(1, 0.75 + 0.25*min(1, gap/max(d,eps)));
else
    kap = 1;
end

P = struct('name',o.name,'material',o.material,'family','cap_pin', ...
    'n_units',o.n_units,'n_sheds',o.n_units,'pitch',o.H,'s_over_p',o.H/(R-o.r_cap), ...
    'D_disc',o.D,'L_disc',o.L_disc,'rib_depth',d,'n_ribs',nr, ...
    'L_arc',o.n_units*o.H,'kappa',kap);
P.unit_of_edge = uoe;
P = profile_from_polyline(rz, zone, P, dl_max);
end

function [pts, C, zon] = disc_polyline(o, R, d)
% Single disc polygon (local z: pin exit at z=0). d: rib depth
zb0 = 2.0;  zb1 = 3.5;                  % underside baseline (neck -> rim)
zrim_top = 5.0;  zcap = 11.0;
zb  = @(r) zb0 + (r - o.r_neck)*(zb1 - zb0)/(R - 0.5 - o.r_neck);
pts = [o.r_pin 0; o.r_neck zb0];
zon = 2;                                  % neck (counted as underside)
nr  = o.n_ribs;
if nr > 0
    rc = linspace(o.r_neck, R - 1.0, nr+2);  rc = rc(2:end-1);
    for j = 1:nr
        a = rc(j) - o.w_rib/2;  b = rc(j) + o.w_rib/2;
        pts = [pts; a zb(a); a zb(a)-d; b zb(b)-d; b zb(b)];  %#ok<AGROW>
        zon = [zon; 2; 2; 2; 2];                              %#ok<AGROW>
    end
end
pts = [pts; R zb1; R zrim_top; o.r_cap zcap];
zon = [zon; 2; 1; 1];
C = sum(hypot(diff(pts(:,1)), diff(pts(:,2))));
end

function o = fill_defaults(o)
d = struct('name','disc','material','porcelain','n_units',1,'D',25.5,'H',14.6, ...
    'L_disc',29.5,'n_ribs',2,'r_pin',1.8,'r_neck',3.0,'r_cap',5.5,'w_rib',1.0);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o,f{k}) || isempty(o.(f{k})), o.(f{k}) = d.(f{k}); end
end
end
