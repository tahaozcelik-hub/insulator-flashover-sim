function cal = calibrate_model(do_plot)
%CALIBRATE_MODEL Calibrates the model's wetting efficiency coefficients against
%   literature experimental data and produces the comparison plots.
%
%   Targets (AC, kV rms):
%   [T1,T2] Single porcelain disc, solid layer - cold fog, critical voltage
%           Uc = (0.12*L + 2.43) * ESDD^-0.325            (Topalis et al. 2001)
%   [T3]    Glass: 10% higher than porcelain of the same geometry  (Yang et al. 2019)
%           Independent check: E_L = 15.5*ESDD^-0.34 kV/m   (Zhang et al. 2016)
%   [T4]    SiR composite, solid layer, ESDD/NSDD = 0.2/1.0, HYDROPHILIC (HC7)
%           84.0-96.7 kV/m per dry arcing distance, mean 92 (Nan et al. 2021,
%           Tables 3-4: gradients from U50 values of the hydrophilic surface)
%
%   In order: AC arc constants A,n (T1+T2, eta_wet = 1) -> eta_mat.glass (T3)
%   -> eta_mat.SiR/EPDM (T4) -> DC arc constant A (DC/AC rms = 0.9)

if nargin < 1, do_plot = true; end
root = startup_project();
prm  = default_params();
envF = @(E,N) env_defaults(struct('ESDD',E,'NSDD',N,'RH',100,'fog',1,'T',20, ...
    'rain',0,'t_dep',0,'t_wet',0,'years',0,'altitude',0,'vtype','AC'));

% --- single discs -----------------------------------------------------
Pps = profile_cap_pin(struct('material','porcelain','D',25.5,'H',14.6,'L_disc',29.5,'n_ribs',2));
Ppf = profile_cap_pin(struct('material','porcelain','D',28.0,'H',14.6,'L_disc',44.0,'n_ribs',3));
Pgf = profile_cap_pin(struct('material','glass','D',28.0,'H',14.6,'L_disc',40.0,'n_ribs',3));
Esd = [0.03 0.05 0.1 0.2 0.35];
topalis = @(L,E) (0.12*L + 2.43) .* E.^-0.325;
T1 = topalis(29.5, Esd);  T2 = topalis(44.0, Esd);
Eg = [0.027 0.045 0.078 0.1];
T3 = 15.5*Eg.^-0.34 * 0.40;                           % kV / disk

U = @(P,E,N,p) arrayfun(@(e) critical_flashover(P, layer_conductivity(P, envF(e,N), p), 'AC', p, 0).U50_kV, E);

% 1) AC arc constants A, n (eta_wet = 1: solid layer assumed fully wetted)
prm.layer.eta_wet = 1.0;
f1 = @(q) sum(log(U(Pps,Esd,0.1,setarc(prm,'AC',exp(q(1)),q(2)))./T1).^2) + ...
          sum(log(U(Ppf,Esd,0.1,setarc(prm,'AC',exp(q(1)),q(2)))./T2).^2);
q = fminsearch(f1, [log(100) 0.5], optimset('TolX',1e-6,'TolFun',1e-9,'MaxFunEvals',2000));
prm.arc.AC.A = exp(q(1));  prm.arc.AC.n = q(2);

% 2) glass: per the same laboratory comparison (Yang et al. 2019, glass gradient is
%    4.9-17% higher than porcelain) 10% higher than porcelain of the same geometry.
%    The Zhang (2016) data are reported as an independent check.
Ppg = Pgf;  Ppg.material = 'porcelain';
T3rel = 1.10*U(Ppg,Eg,0.1,prm);
f3 = @(lg) sum(log(U(Pgf,Eg,0.1,setm(prm,'glass',exp(lg)))./T3rel).^2);
lg = fminbnd(f3, log(0.1), log(5));
prm.layer.eta_mat.glass = exp(lg);

% 3) SiR composite (154 kV design). The Nan 2021 gradients are for a hydrophilic (HC7) surface
%    -> t_dep = 0 (no transfer, HC7). HC~5.5 (t_dep = 15 h) is used only
%    for the HC ratio check.
Pc = insulator_library(154, 'SiR_composite', 'c');
envC = @(E) setfield(setfield(envF(E,1.0),'t_dep',0),'t_wet',0); %#ok<SFLD>
envC55 = @(E) setfield(setfield(envF(E,1.0),'t_dep',15),'t_wet',0); %#ok<SFLD>
Uc  = @(p,E) arrayfun(@(e) critical_flashover(Pc, layer_conductivity(Pc, envC(e), p), 'AC', p, 0).U50_kV, E);
Uc55 = @(p,E) arrayfun(@(e) critical_flashover(Pc, layer_conductivity(Pc, envC55(e), p), 'AC', p, 0).U50_kV, E);
T4  = 92 * Pc.L_arc/100;
f4 = @(ls) log(Uc(setm(setm(prm,'SiR',exp(ls)),'EPDM',exp(ls)),0.2)/T4)^2;
ls = fminbnd(f4, log(0.05), log(20));
prm.layer.eta_mat.SiR = exp(ls);  prm.layer.eta_mat.EPDM = exp(ls);

% 4) DC arc constant A (n = 0.52, Zhang 2010): DC/AC(rms) = 0.9 (porcelain, ESDD 0.1)
Ps3 = insulator_library(154,'porcelain_std','c');
sg  = layer_conductivity(Ps3, envF(0.1,0.1), prm);
Uac = critical_flashover(Ps3,sg,'AC',prm,0).U50_kV;
f5  = @(la) log(critical_flashover(Ps3,sg,'DC',setarc(prm,'DC',exp(la),prm.arc.DC.n),0).U50_kV/(0.9*Uac))^2;
la  = fminbnd(f5, log(5), log(500));
prm.arc.DC.A = exp(la);

% --- result metrics ----------------------------------------------------
cal.A_AC = prm.arc.AC.A;  cal.n_AC = prm.arc.AC.n;  cal.A_DC = prm.arc.DC.A;  cal.n_DC = prm.arc.DC.n;
cal.eta_wet  = prm.layer.eta_wet;
cal.eta_glass = prm.layer.eta_mat.glass;
cal.eta_polymer = prm.layer.eta_mat.SiR;
u1 = U(Pps,Esd,0.1,prm); u2 = U(Ppf,Esd,0.1,prm); u3 = U(Pgf,Eg,0.1,prm);
Ec = [0.05 0.1 0.2 0.4 1.0]; u4 = Uc(prm, Ec);
cal.err_T1 = 100*(u1./T1 - 1);  cal.err_T2 = 100*(u2./T2 - 1);
cal.err_T3 = 100*(u3./T3 - 1);
cal.a_porc = -polyfit(log(Esd), log(u1), 1)*[1;0];
cal.a_glass = -polyfit(log(Eg), log(u3), 1)*[1;0];
cal.a_SiR = -polyfit(log(Ec), log(u4), 1)*[1;0];
cal.SiR_grad_kVm = u4/(Pc.L_arc/100);
% HC effect: HC~5.5 / HC7 and HC1.5 / HC7
uh7 = critical_flashover(Pc, layer_conductivity(Pc, envF(0.2,1.0), prm),'AC',prm,0).U50_kV;      % t_dep=0 -> HC7
uh5 = Uc55(prm,0.2);
e1 = setfield(setfield(envF(0.2,1.0),'t_dep',1000),'t_wet',0); %#ok<SFLD>
uh1 = critical_flashover(Pc, layer_conductivity(Pc, e1, prm),'AC',prm,0).U50_kV;
cal.ratio_HC55_HC7 = uh5/uh7;  cal.ratio_HCnew_HC7 = uh1/uh7;
% NSDD exponent (porcelain)
Nn = [0.05 0.1 0.5 1 2];
un = arrayfun(@(n) critical_flashover(Pps, layer_conductivity(Pps, envF(0.1,n), prm),'AC',prm,0).U50_kV, Nn);
cal.b_NSDD = -polyfit(log(Nn), log(un), 1)*[1;0];
% DC / AC (standard porcelain, 0.1) -- 0.9 by definition
cal.DC_over_ACrms = critical_flashover(Ps3,sg,'DC',prm,0).U50_kV / critical_flashover(Ps3,sg,'AC',prm,0).U50_kV;
% altitude: 0 -> 2000 m
cal.alt2000_ratio = critical_flashover(Ps3,sg,'AC',prm,2000).U50_kV / critical_flashover(Ps3,sg,'AC',prm,0).U50_kV;
cal.prm = prm;

save(fullfile(root,'data','processed','calibration.mat'),'cal');
print_report(cal);

if do_plot
    figure('Color','w','Position',[80 80 1250 380]);
    subplot(1,3,1);
    loglog(Esd,T1,'ko',Esd,u1,'b-',Esd,T2,'ks',Esd,u2,'r-','LineWidth',1.2); grid on
    xlabel('ESDD [mg/cm^2]'); ylabel('U_c / disk [kV rms]');
    legend('Topalis 2001 relation, std','Model std','Topalis 2001 relation, fog','Model fog','Location','southwest');
    title('Porcelain disc');
    subplot(1,3,2);
    loglog(Eg,T3/0.40,'ko',Eg,u3/0.40,'b-','LineWidth',1.2); grid on
    xlabel('ESDD [mg/cm^2]'); ylabel('E_L [kV/m creepage distance]'); title('Glass disc (Zhang 2016)');
    legend('Zhang 2016 measurement','Model (glass = 1.10 x porcelain)');
    subplot(1,3,3);
    loglog(Ec, cal.SiR_grad_kVm,'b-o', 0.2, 92,'kp','MarkerSize',10,'LineWidth',1.2); grid on
    xlabel('ESDD [mg/cm^2]'); ylabel('U_{50} / arcing distance [kV/m]');
    title('SiR composite 154 kV (NSDD 1.0, HC7)'); legend('Model','Nan 2021 (84-97)');
    exportgraphics(gcf, fullfile(root,'results','figures','calibration.png'),'Resolution',150);
end
end

function p = setf(p, f, v), p.layer.(f) = v; end
function p = setarc(p, t, A, n), p.arc.(t).A = A; p.arc.(t).n = n; end
function p = setm(p, m, v), p.layer.eta_mat.(m) = v; end

function print_report(c)
fprintf('\n=== CALIBRATION ===\n');
fprintf('AC: A = %.1f, n = %.3f | DC: A = %.1f, n = %.2f\n', c.A_AC, c.n_AC, c.A_DC, c.n_DC);
fprintf('eta_wet = %.3f | eta_glass = %.3f | eta_polymer = %.3f\n', c.eta_wet, c.eta_glass, c.eta_polymer);
fprintf('Porcelain std error %%: %s\n', sprintf('%6.1f', c.err_T1));
fprintf('Porcelain fog error %%: %s\n', sprintf('%6.1f', c.err_T2));
fprintf('Glass - Zhang 2016 difference %% (independent check, different test method): %s\n', sprintf('%6.1f', c.err_T3));
fprintf('ESDD exponent a: porcelain %.3f (lit. 0.30-0.35) | glass %.3f (0.34) | SiR %.3f (0.20-0.39)\n', c.a_porc, c.a_glass, c.a_SiR);
fprintf('NSDD exponent b: %.3f (lit. 0.12-0.16)\n', c.b_NSDD);
fprintf('SiR gradient kV/m (ESDD .05 .1 .2 .4 1): %s\n', sprintf('%6.1f', c.SiR_grad_kVm));
fprintf('U50(HC~5.5)/U50(HC7) = %.3f (lit. 1.135-1.21) | U50(new SiR)/U50(HC7) = %.3f (lit. ~1.3-2)\n', c.ratio_HC55_HC7, c.ratio_HCnew_HC7);
fprintf('DC/AC(rms) = %.3f (lit. ~0.8-1.0) | U(2000 m)/U(0 m) = %.3f\n', c.DC_over_ACrms, c.alt2000_ratio);
end
