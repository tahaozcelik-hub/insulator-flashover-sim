function E = simulate_episode(P, LTk, site, years, prm, o)
%SIMULATE_EPISODE Time-series simulation of one insulator at one site over o.days
%   days (step o.dt_h hours).
%
%   Weather   : daily temperature cycle + AR(1) deviations, relative humidity from the
%         dew-point depression, nocturnal fog formation, Markov-chain rain, wind,
%         salt/dust storms (coastal/desert).
%   Pollution : wind-enhanced deposition approaching saturation (top/bottom surface
%         separate), rain washing (strong on the top surface, weak on the bottom).
%   HC        : pollution age (t_dep, mass-weighted) and effective wetting duration (t_wet;
%         recovery with tau_rec when dry) feed the hydrophobicity model.
%   At each step: static model -> U50, safety margin; leakage current table
%   (LTk) -> field-measurable leakage current features (+ measurement noise).
%
%   Output E.meas [nT x 10]: I_pk, I_rms, h3, h5, pulse_rate, T, RH, rain, wind, hour
%   (column names in E.meas_names), E.hidden [nT x 10] (E.hidden_names)

if nargin < 6, o = struct(); end
if ~isfield(o,'days'),  o.days = 21; end
if ~isfield(o,'dt_h'),  o.dt_h = 1/3; end
if ~isfield(o,'tau_rec'), o.tau_rec = 10; end
dt = o.dt_h;  nT = round(o.days*24/dt);
Vs = P.Um_kV/sqrt(3);
Eloc = min(P.E_seg_kVcm, P.Emax_kVcm);
stress = min(1 + 0.5*(Eloc/4.2).^2, 5);

% --- initial state -------------------------------------------------
Et = site.Esat*rand*0.5;  Eb = site.Esat*(0.2 + 0.6*rand);
N  = site.Nsat*(0.2 + 0.6*rand);
age = 24*(5 + 60*rand);              % pollution age [h]
t_wet = 0;
Tbar = site.Tm + 2*randn;  dep = site.dTd*(0.7 + 0.6*rand);
raining = false; rint = 0; storm = 0; storm_rate = 0;
wind = site.wind;  h0 = 24*rand;     % random start hour

mn = {'I_pk_mA','I_rms_mA','h3','h5','pulse_rate','T_C','RH','rain_mmh','wind_ms','hour'};
hn = {'ESDD','NSDD','TB','fog','HC','sigma_uS','U50_kV','margin','storm','R_log10'};
M = zeros(nT, numel(mn), 'single');  H = zeros(nT, numel(hn), 'single');

for k = 1:nT
    hod = mod(h0 + k*dt, 24);
    % ---- weather -----------------------------------------------------------
    Tbar = Tbar - (Tbar - site.Tm)*dt/72 + 1.0*sqrt(dt/24)*randn;
    T = Tbar + site.Tamp*cos(2*pi*(hod - 15)/24);
    dep = max(0, dep - (dep - site.dTd)*dt/24 + 1.5*sqrt(dt/24)*randn);
    if ~raining && rand < site.p_rain*dt
        raining = true; rint = exp(log(site.rain_med) + 0.8*randn);
    elseif raining && rand < dt/site.rain_dur
        raining = false; rint = 0;
    end
    if raining, rint = max(0.1, rint*exp(0.25*sqrt(dt)*randn)); end
    if storm <= 0 && site.p_storm > 0 && rand < site.p_storm/24*dt
        storm = 6 + 12*rand;
        dE = site.storm_E(1) + (site.storm_E(2)-site.storm_E(1))*rand;
        storm_rate = dE/storm;                              % [mg/cm^2/h]
    end
    wind = max(0.2, wind + (site.wind - wind)*dt/6 + 0.8*sqrt(dt)*randn);
    dep_eff = dep/site.fog_bias;
    if raining, dep_eff = min(dep_eff, 0.6); end
    if storm > 0
        wind = max(wind, 10 + 6*rand);  dep_eff = min(dep_eff, 0.4 + rand);
    end
    Td = Tbar - dep_eff;
    RH = min(100, 100*es(Td)/es(T));
    fog = min(max((RH - 96)/4, 0), 1) * (1 - 0.7*(wind > 4));
    rain = raining*rint;

    % ---- pollution deposition / washing -------------------------------------
    fw = 1 + wind/5;
    dEt = site.rE*dt/24*fw*(1 - Et/site.Esat);
    dEb = 1.3*site.rE*dt/24*fw*(1 - Eb/(1.3*site.Esat));
    dN  = site.rN*dt/24*fw*(1 - N/site.Nsat);
    if storm > 0
        dEt = dEt + 1.2*storm_rate*dt;  dEb = dEb + 0.8*storm_rate*dt;
        storm = storm - dt;
    end
    Eold = Et + Eb;
    Et = max(1e-4, (Et + max(dEt,0))*exp(-0.15*rain*dt));
    Eb = max(1e-4, (Eb + max(dEb,0))*exp(-0.02*rain*dt));
    N  = max(1e-3, (N + max(dN,0))*exp(-0.04*rain*dt));
    age = age*Eold/max(Eold + max(dEt,0) + max(dEb,0), eps) + dt;

    wet = RH >= 90 || fog > 0.2 || rain > 0.1;
    if wet, t_wet = t_wet + dt; else, t_wet = t_wet*exp(-dt/o.tau_rec); end

    % ---- physical model --------------------------------------------------
    env = struct('ESDD',(Et+Eb)/2,'NSDD',N,'TB',Et/Eb,'RH',RH,'T',T,'fog',fog, ...
        'rain',rain,'kappa_rain',site.kappa_rain,'altitude',site.alt,'vtype','AC', ...
        'years',years,'UV',site.UV,'t_dep',age,'t_wet',t_wet,'stress',stress, ...
        'wash_state',true);
    r = simulate_flashover(P, env, prm);
    Rlog = log10(Vs*1e3/(r.I_leak_mA*1e-3));
    f = leak_interp(LTk, Rlog, Vs);

    % ---- measurement (noisy) ----------------------------------------------
    Ipk  = f(1)*exp(0.08*randn + 0.12*abs(randn));
    Irms = f(2)*exp(0.05*randn);
    M(k,:) = [Ipk Irms max(0,f(3)+0.01*randn) max(0,f(4)+0.005*randn) ...
              f(6)*f(5)*exp(0.1*randn) T+0.3*randn min(100,max(0,RH+2*randn)) ...
              rain*exp(0.1*randn) wind*exp(0.1*randn) hod];
    H(k,:) = [env.ESDD N env.TB fog r.HC r.sigma_uS r.U50_kV r.margin double(storm>0) Rlog];
end
E.meas = M;  E.hidden = H;  E.meas_names = mn;  E.hidden_names = hn;
E.dt_h = dt;
end

function e = es(T)
e = 6.112*exp(17.62*T./(243.12 + T));        % saturation vapor pressure [hPa] (Magnus)
end

function f = leak_interp(L, x, Vs)
% Interpolation from the leakage current table over log10(R) (out of range: purely resistive)
if x >= L.logR(end)
    Ip = sqrt(2)*Vs*1e3/10^x*1e3;            % [mA]
    f = [Ip Ip/sqrt(2) 0 0 0 0 0];
elseif x <= L.logR(1)
    f = L.F(1,:);
else
    f = interp1(L.logR, L.F, x, 'linear');
end
end
