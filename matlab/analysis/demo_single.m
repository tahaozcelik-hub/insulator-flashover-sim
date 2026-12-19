%DEMO_SINGLE All model steps for a single insulator and external-condition scenario.
%   cd <repo>/matlab ; startup_project ; demo_single
root = startup_project();
prm  = default_params();

P = insulator_library(154, 'SiR_composite', 'c');

env = env_defaults(struct( ...
    'ESDD', 0.08, 'NSDD', 0.4, 'TB', 0.5, ...  % pollution
    'RH', 92, 'T', 15, 'fog', 0.6, 'rain', 0, ... % weather
    'altitude', 1000, 'vtype', 'AC', ...          % location and voltage
    'years', 8, 'UV', 1.2, 't_dep', 72, 't_wet', 3));

res = simulate_flashover(P, env, prm);
fprintf('\n%s\n', P.name);
fprintf('  Creepage distance %.1f cm, arcing distance %.1f cm, F = %.2f\n', P.L_creep, P.L_arc, P.F);
fprintf('  Effective HC = %.2f (permanent %.2f), k_h = %.2f\n', res.HC, res.HC_perm, res.k_h);
fprintf('  Mean layer conductivity = %.2f uS\n', res.sigma_uS);
fprintf('  U50 = %.1f kV rms  (service %.1f kV, ratio %.2f, P_fo = %.3g)\n', ...
    res.U50_kV, res.V_service_kV, res.margin, res.P_fo);

% Dynamic leakage current: service voltage and 1.2*U50
[sig, ~] = layer_conductivity(P, env, prm);
d1 = dynamic_flashover(P, sig, res.V_service_kV, 'AC', prm, struct('t_end',0.2));
d2 = dynamic_flashover(P, sig, 1.2*res.U50_kV, 'AC', prm, struct('t_end',0.5));

figure('Color','w','Position',[100 100 1100 420]);
subplot(1,3,1); plot_profile(P, gca);
subplot(1,3,2); plot(d1.t*1e3, d1.i*1e3); grid on
xlabel('t [ms]'); ylabel('i [mA]'); title('Service voltage');
subplot(1,3,3); yyaxis left; plot(d2.t*1e3, d2.i); ylabel('i [A]');
yyaxis right; plot(d2.t*1e3, d2.x/d2.L); ylabel('x/L');
xlabel('t [ms]'); grid on; title(sprintf('1.2 U_{50}: flashover = %d', d2.flashover));
exportgraphics(gcf, fullfile(root,'results','figures','demo_single.png'), 'Resolution', 150);
