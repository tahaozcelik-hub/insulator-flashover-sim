function P = insulator_library(Vsys_kV, design, sps, dl_max)
%INSULATOR_LIBRARY Builds an insulator profile from the system voltage, design
%   type and pollution class.
%
%   Vsys_kV : 34.5 | 154 | 380  (nominal system voltage, phase-to-phase)
%   design  : 'SiR_composite' | 'EPDM_composite' |
%             'porcelain_std' | 'porcelain_fog' | 'glass_std' | 'glass_fog'
%   sps     : IEC 60815-1 design pollution class 'a'..'e' (sets the creepage distance)
%
%   Creepage distance:  L = RUSCD(sps) * Um/sqrt(3)   (IEC 60815-1, phase-to-ground)
%   Number of discs: n = max(n_min(Um), ceil(L / L_disc))
%
%   Example: P = insulator_library(154, 'SiR_composite', 'c');

if nargin < 3 || isempty(sps), sps = 'c'; end
if nargin < 4, dl_max = 0.5; end

% IEC 60815-1 reference unified specific creepage distance RUSCD [mm/kV]
ruscd = struct('a',22.0,'b',27.8,'c',34.7,'d',43.3,'e',53.7);
lv = level_data(Vsys_kV);
L_req = ruscd.(lower(sps)) * lv.Um/sqrt(3) / 10;    % [cm]

switch design
    case {'SiR_composite','EPDM_composite'}
        mat = strtok(design,'_');
        o = struct('name',sprintf('%s_%gkV_%s',design,Vsys_kV,sps), ...
            'material',mat,'rc',lv.rc,'R_big',lv.Rb,'R_small',lv.Rs, ...
            'L_arc',lv.L_arc,'L_creep',max(L_req, 1.6*lv.L_arc));
        P = profile_composite(o, dl_max);

    case {'porcelain_std','porcelain_fog','glass_std','glass_fog'}
        [mat, typ] = strtok(design,'_');  typ = typ(2:end);
        dd = disc_catalog(mat, typ);
        n  = max(lv.n_min, ceil(L_req/dd.L_disc));
        dd.name = sprintf('%s_%gkV_%s_n%d',design,Vsys_kV,sps,n);
        dd.material = mat;  dd.n_units = n;
        P = profile_cap_pin(dd, dl_max);
    otherwise
        error('Unknown design: %s', design);
end

P.design   = design;
P.Vsys_kV  = Vsys_kV;
P.Um_kV    = lv.Um;
P.sps      = lower(sps);
P.L_req    = L_req;
P.USCD     = P.L_creep*10/(lv.Um/sqrt(3));   % achieved [mm/kV]
P.CF       = P.L_creep/P.L_arc;               % creepage factor
end

function lv = level_data(V)
% Typical dimensions by voltage level (composite) and minimum number of discs
switch V
    case 34.5
        lv = struct('Um',36, 'L_arc',42, 'rc',1.25,'Rb',5.0,'Rs',4.0,'n_min',3);
    case 154
        lv = struct('Um',170,'L_arc',140,'rc',1.5, 'Rb',6.0,'Rs',4.8,'n_min',9);
    case 380
        lv = struct('Um',420,'L_arc',330,'rc',1.8, 'Rb',7.5,'Rs',6.0,'n_min',19);
    otherwise
        error('Supported voltages: 34.5, 154, 380 kV');
end
end

function dd = disc_catalog(mat, typ)
% Typical U120B / U120BP class disc data (close to IEC 60305 dimensions)
switch [mat '_' typ]
    case 'porcelain_std', dd = struct('D',25.5,'H',14.6,'L_disc',29.5,'n_ribs',2);
    case 'porcelain_fog', dd = struct('D',28.0,'H',14.6,'L_disc',44.0,'n_ribs',3);
    case 'glass_std',     dd = struct('D',25.5,'H',14.6,'L_disc',32.0,'n_ribs',2);
    case 'glass_fog',     dd = struct('D',28.0,'H',14.6,'L_disc',44.5,'n_ribs',3);
end
end
