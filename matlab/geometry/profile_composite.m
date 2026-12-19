function P = profile_composite(o, dl_max)
%PROFILE_COMPOSITE Generates the profile of a composite (SiR/EPDM) long-rod insulator.
%   o: struct
%     .name, .material ('SiR'|'EPDM')
%     .rc        core (rod + housing) radius [cm]
%     .R_big, .R_small   large/small shed radii [cm]
%     .alternate  if true, large/small sheds alternate
%     .h          shed root half-thickness [cm]
%     .t_tip      shed tip thickness [cm]
%     .a_bot      underside slope [degrees]
%     .e_end      shed-free core length at the ends [cm]
%     .L_arc      target arcing distance (dry arc) [cm]
%     .L_creep    target creepage distance [cm]
%     .sp_min     minimum allowed s/p (IEC 60815-3)
%   The creepage path is defined from the HV end (z=0, bottom) to the ground end (top).

if nargin < 2, dl_max = 0.5; end
o = fill_defaults(o);

Rb = o.R_big; Rs = o.R_small;
for it = 1:30
    eb = shed_extra(o.rc, Rb, o);
    es = shed_extra(o.rc, Rs, o);
    if o.alternate
        n = max(2, round(2*(o.L_creep - o.L_arc)/(eb+es)));
    else
        n = max(1, round((o.L_creep - o.L_arc)/eb));
    end
    s = (o.L_arc - 2*o.e_end)/n;              % spacing between centers of adjacent sheds
    if o.alternate, s_same = 2*s; else, s_same = s; end
    s_p = s_same/(Rb - o.rc);
    if s_p >= o.sp_min && s > 2*o.h + 0.8, break, end
    Rb = Rb*1.06; Rs = Rs*1.06;                % enlarge sheds, retry
end

% --- polygon ------------------------------------------------------------
rz = [o.rc 0];  zone = [];
for k = 1:n
    zc = o.e_end + (k-0.5)*s;                  % shed center
    if o.alternate && mod(k,2)==0, R = Rs; else, R = Rb; end
    zb_tip = zc - o.h - (R-o.rc)*tand(o.a_bot);
    pts = [o.rc zc-o.h; R zb_tip; R zb_tip+o.t_tip; o.rc zc+o.h];
    rz   = [rz; pts];                          %#ok<AGROW>
    zone = [zone; 3; 2; 1; 1];                 %#ok<AGROW>  core, underside, tip, top
end
rz   = [rz; o.rc o.L_arc];
zone = [zone; 3];

P = struct('name',o.name,'material',o.material,'family','composite', ...
           'n_units',1,'n_sheds',n,'pitch',s,'s_over_p',s_p, ...
           'rc',o.rc,'R_big',Rb,'R_small',Rs,'L_arc',o.L_arc);
P.kappa = min(1, 0.6 + 0.4*s_p);   % arc creepage utilization (bridging) factor
P = profile_from_polyline(rz, zone, P, dl_max);
end

function e = shed_extra(rc, R, o)
% Extra creepage added by one shed (root thickness subtracted)
bot = hypot(R-rc, (R-rc)*tand(o.a_bot));
zb_tip = -o.h - (R-rc)*tand(o.a_bot);
top = hypot(R-rc, o.h - (zb_tip + o.t_tip));
e = bot + o.t_tip + top - 2*o.h;
end

function o = fill_defaults(o)
d = struct('name','composite','material','SiR','rc',1.4,'R_big',5.0, ...
    'R_small',4.0,'alternate',true,'h',0.6,'t_tip',0.5,'a_bot',3, ...
    'e_end',2.0,'L_arc',40,'L_creep',110,'sp_min',0.75);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o,f{k}) || isempty(o.(f{k})), o.(f{k}) = d.(f{k}); end
end
end
