function env = env_defaults(env)
%ENV_DEFAULTS Completes the environment struct with default values.
%   Fields (units):
%     ESDD   [mg/cm^2]  equivalent salt deposit density (mean)
%     NSDD   [mg/cm^2]  non-soluble deposit density
%     TB     [-]        top/bottom surface ESDD ratio (top/bottom; typically 0.1-1)
%     RH     [%]        relative humidity
%     T      [C]        ambient temperature
%     fog    [0-1]      fog/mist density (1 = dense clean fog)
%     rain   [mm/h]     rain intensity
%     kappa_rain [uS/cm] rain water conductivity
%     altitude [m]      altitude
%     vtype  'AC'|'DC'  voltage type
%     years  [years]    service age (polymer ageing)
%     UV     [-]        relative UV load (1 = mid-latitude reference)
%     t_dep  [h]        time since deposit accumulation (hydrophobicity transfer)
%     t_wet  [h]        continuous wetting duration (temporary hydrophobicity loss)
%     stress [-]        relative electrical stress (from FEM; 1 = reference)

if nargin < 1, env = struct(); end
d = struct('ESDD',0.1,'NSDD',0.5,'TB',1.0,'RH',95,'T',20,'fog',1.0, ...
    'rain',0,'kappa_rain',50,'altitude',0,'vtype','AC','years',0,'UV',1, ...
    't_dep',48,'t_wet',1,'stress',1);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(env,f{k}) || isempty(env.(f{k})), env.(f{k}) = d.(f{k}); end
end
end
