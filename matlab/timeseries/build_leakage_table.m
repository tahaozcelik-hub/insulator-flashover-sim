function LT = build_leakage_table(cachefile, outfile, o)
%BUILD_LEAKAGE_TABLE For each insulator variant, tabulates leakage current
%   features at service voltage (AC) as a function of the total pollution-layer
%   resistance (dynamic Mayr arc model).
%
%   The reference conductivity distribution (ESDD 0.1, NSDD 0.1, TB 0.5, full wetting,
%   hydrophilic) is swept with a scale factor s: sigma = s * sigma_ref.
%   In the time-series simulation the features are obtained by interpolation
%   over log10(R_total) (surrogate model). Runs in parallel (parfor).
%
%   LT(k).key, .logR (ascending), .F (nS x 7: I_pk I_rms h3 h5 arc_frac ign_rate flashover)
%
%   Total dry-band width (dryband_width): about 1 cm of dry band is assumed around
%   the pin of each disc, and about 0.5 cm at each shed trunk of a composite insulator.

if nargin < 3, o = struct(); end
if ~isfield(o,'s'),     o.s = logspace(-3.5, 1.5, 36); end
if ~isfield(o,'t_end'), o.t_end = 0.24; end
prm = default_params();
S = load(cachefile, 'C');  C = S.C;
envr = env_defaults(struct('ESDD',0.1,'NSDD',0.1,'TB',0.5,'RH',100,'fog',1, ...
    't_dep',0,'t_wet',0,'years',0,'vtype','AC'));
nK = numel(C);  sv = o.s;  te = o.t_end;  Idb = prm.leak.I_db;
keys = {C.key};  out = cell(nK,1);
ensure_pool(20);
tic
parfor k = 1:nK
    P  = C(k).P;
    sig0 = layer_conductivity(P, envr, prm);
    Vs = P.Um_kV/sqrt(3);
    x0 = dryband_width(P);
    F = zeros(numel(sv), 7);  logR = zeros(numel(sv),1);
    for j = 1:numel(sv)
        sig = sv(j)*sig0;
        d = dynamic_flashover(P, sig, Vs, 'AC', prm, struct('t_end',te,'I_db',Idb,'x0',x0));
        f = leakage_features(d);
        F(j,:) = [f.I_pk f.I_rms f.h3 f.h5 f.arc_frac f.ign_rate f.flashover];
        logR(j) = log10(d.R_total);
    end
    [logR, ix] = sort(logR);
    out{k} = struct('key',keys{k},'logR',logR,'F',F(ix,:));
end
LT = vertcat(out{:});
fprintf('Leakage current table: %d variants, %.0f s\n', nK, toc);
if nargin >= 2 && ~isempty(outfile), save(outfile, 'LT'); end
end
