%VALIDATE_TRENDS Parameter sensitivities of the calibrated model (154 kV, class c).
%   Each panel sweeps one external condition while the others are held at the reference:
%   ESDD 0.1, NSDD 0.1, RH 100 %, fog 1, T 20 C, altitude 0, t_dep 24 h,
%   t_wet 1 h, age 0. Output: results/figures/trends_154kV.png
root = startup_project();
prm  = default_params();
designs = {'SiR_composite','EPDM_composite','porcelain_std','porcelain_fog','glass_std','glass_fog'};
lbl = {'SiR','EPDM','Porcelain std','Porcelain fog','Glass std','Glass fog'};
ref = struct('ESDD',0.1,'NSDD',0.1,'RH',100,'fog',1,'T',20,'altitude',0, ...
             't_dep',24,'t_wet',1,'years',0,'rain',0,'vtype','AC');
S = load(fullfile(root,'data','processed','profile_cache.mat'),'C');  keys = {S.C.key};

sweeps = { ...
  'ESDD',     logspace(log10(0.01),log10(0.5),12), 'ESDD [mg/cm^2]', 'log';
  'NSDD',     logspace(log10(0.02),log10(3),12),   'NSDD [mg/cm^2]', 'log';
  'RH',       linspace(60,100,12),                 'Relative humidity [%] (no fog)', 'lin';
  'years',    linspace(0,30,12),                   'Service age [years]', 'lin';
  'altitude', linspace(0,3000,12),                 'Altitude [m]', 'lin';
  't_wet',    logspace(-1,log10(48),12),           'Continuous wetting [h]', 'log'};

figure('Color','w','Position',[40 40 1300 720]);
for s = 1:size(sweeps,1)
    subplot(2,3,s); hold on; grid on; box on
    for d = 1:numel(designs)
        P = S.C(strcmp(keys, sprintf('%s|154|c|1', designs{d}))).P;
        Eloc = min(P.E_seg_kVcm, P.Emax_kVcm);
        u = zeros(size(sweeps{s,2}));
        for k = 1:numel(u)
            env = ref;  env.(sweeps{s,1}) = sweeps{s,2}(k);
            if strcmp(sweeps{s,1},'RH'), env.fog = 0; end
            env.stress = min(1 + 0.5*(Eloc/4.2).^2, 5);
            r = simulate_flashover(P, env, prm);
            u(k) = r.U50_kV;
        end
        plot(sweeps{s,2}, u, 'LineWidth', 1.4);
    end
    yline(170/sqrt(3), 'k--', 'U_m/\surd3');
    if strcmp(sweeps{s,4},'log'), set(gca,'XScale','log'); end
    xlabel(sweeps{s,3}); ylabel('U_{50} [kV rms]');
    if s == 1, legend([lbl {'service'}], 'Location','northeast','FontSize',7); end
end
sgtitle('154 kV, IEC 60815 class c design, with grading ring: calibrated model sensitivities');
exportgraphics(gcf, fullfile(root,'results','figures','trends_154kV.png'),'Resolution',150);
