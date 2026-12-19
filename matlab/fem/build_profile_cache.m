function C = build_profile_cache(outfile, o)
%BUILD_PROFILE_CACHE Computes and stores the profiles and electrical stress for all
%   design / voltage / pollution class / grading ring combinations.
%
%   Composite: FEM surface field E(s) is mapped onto the segments -> P.E_seg_kVcm
%   Disc    : capacitance-ladder disc shares are mapped onto the segments
%   Stress (ageing acceleration) factor:
%       a_E(s) = 1 + 0.5*(E(s)/E_ref)^2 ,  E_ref = 4.2 kV/cm (EPRI)
%
%   C : struct array; C(k).P profile, .key 'design|V|sps|ring'

if nargin < 2, o = struct(); end
if ~isfield(o,'designs'), o.designs = {'SiR_composite','EPDM_composite','porcelain_std','porcelain_fog','glass_std','glass_fog'}; end
if ~isfield(o,'levels'),  o.levels  = [34.5 154 380]; end
if ~isfield(o,'classes'), o.classes = {'a','b','c','d','e'}; end
E_ref = 4.2;

C = struct('key',{},'P',{});
for i = 1:numel(o.designs)
    for v = o.levels
        for c = 1:numel(o.classes)
            P0 = insulator_library(v, o.designs{i}, o.classes{c});
            seg_s = cumsum(P0.dl) - P0.dl/2;
            Vs = P0.Um_kV/sqrt(3);
            for ring = [false true]
                if v == 34.5 && ring, continue, end
                P = P0;  P.ring = ring;
                if strcmp(P.family,'composite')
                    F = fem_composite_field(P, struct('ring',ring));
                    % FEM creepage coordinate is along the polygon; same path as the segments
                    Es = interp1(F.s, F.E, seg_s, 'linear', 'extrap') * Vs;
                    Es = max(Es, 0);
                    P.E_seg_kVcm = Es;
                    P.Emax_kVcm  = F.Emax_kVcm;
                    P.stress_global = F.stress;
                else
                    S = disc_string_voltage(P, struct('ring',ring));
                    share = S.share(P.unit);                       % disc that the segment belongs to
                    Lu = P.L_creep/P.n_units;
                    P.E_seg_kVcm = share*Vs/Lu;                    % average per disc
                    P.Emax_kVcm  = max(P.E_seg_kVcm);
                    P.stress_global = S.stress;
                end
                P.aging_factor = 1 + 0.5*(P.E_seg_kVcm/E_ref).^2;
                k = numel(C) + 1;
                C(k).key = sprintf('%s|%g|%s|%d', o.designs{i}, v, o.classes{c}, ring);
                C(k).P = P;
                fprintf('%-34s ring=%d  Emax=%5.2f kV/cm  a_E,max=%.2f\n', P.name, ring, P.Emax_kVcm, max(P.aging_factor));
            end
        end
    end
end
if nargin >= 1 && ~isempty(outfile)
    save(outfile, 'C', '-v7.3');
end
end
