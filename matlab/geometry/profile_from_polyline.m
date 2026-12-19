function P = profile_from_polyline(rz, zone, P, dl_max)
%PROFILE_FROM_POLYLINE Builds the discrete segment structure from a creepage polygon.
%   rz   : [M x 2] (r, z) points [cm], in creepage path order (HV -> ground)
%   zone : [M-1 x 1] zone of each edge (1=top surface, 2=bottom surface,
%          3=core/rod, 0=metal - no resistance and no creepage)
%   P    : struct with meta information (its fields are preserved)
%   dl_max : maximum segment length [cm]
%
%   Output fields:
%     P.dl, P.r, P.zone, P.unit : segment length, mean radius, zone, unit number
%     P.L_creep, P.F, P.D_avg   : creepage distance [cm], form factor [-], mean diameter [cm]

if nargin < 4, dl_max = 0.5; end
if ~isfield(P,'unit_of_edge'), P.unit_of_edge = ones(size(zone)); end

dl = []; r = []; zz = []; un = [];
for k = 1:size(rz,1)-1
    p1 = rz(k,:); p2 = rz(k+1,:);
    Lk = hypot(p2(1)-p1(1), p2(2)-p1(2));
    if zone(k) == 0 || Lk == 0
        continue  % metal part: no contribution to creepage
    end
    ns = max(1, ceil(Lk/dl_max));
    t  = (0:ns)'/ns;
    rr = p1(1) + (p2(1)-p1(1))*t;
    dl = [dl; repmat(Lk/ns, ns, 1)];               %#ok<AGROW>
    r  = [r; 0.5*(rr(1:end-1)+rr(2:end))];         %#ok<AGROW>
    zz = [zz; repmat(zone(k), ns, 1)];             %#ok<AGROW>
    un = [un; repmat(P.unit_of_edge(k), ns, 1)];   %#ok<AGROW>
end

P.rz      = rz;
P.edge_zone = zone;
P.dl      = dl;
P.r       = r;
P.zone    = zz;
P.unit    = un;
P.L_creep = sum(dl);
P.F       = sum(dl ./ (2*pi*r));
P.D_avg   = sum(2*r .* dl) / P.L_creep;   % mean diameter along the creepage path
P = rmfield(P, 'unit_of_edge');
end
