function f = leakage_features(d, fsys, t_skip)
%LEAKAGE_FEATURES Extracts field-measurable leakage current features from the
%   dynamic model output (the first t_skip seconds are discarded as transient).
%
%   I_pk   [mA]  peak current (absolute)
%   I_rms  [mA]  RMS value
%   h3, h5 [-]   ratio of the 3rd and 5th harmonics to the fundamental (FFT)
%   arc_frac [-] fraction of time the dry-band arc is burning
%   ign_rate [1/s] arc ignition (discharge pulse) rate
%   flashover    whether flashover occurred at service voltage

if nargin < 2, fsys = 50; end
if nargin < 3, t_skip = 0.04; end
k = d.t > t_skip;
if nnz(k) < 16, k = true(size(d.t)); end      % early flashover: use the whole record
i = d.i(k);  t = d.t(k);
if numel(t) < 2
    f = struct('I_pk',1e3*d.Im_max,'I_rms',NaN,'h3',0,'h5',0,'arc_frac',1, ...
        'ign_rate',0,'flashover',double(d.flashover));
    return
end
f.I_pk  = 1e3*max(abs(i));
f.I_rms = 1e3*sqrt(mean(i.^2));
% trim to an integer number of periods (to reduce spectral leakage error)
Ts = t(2) - t(1);  nper = floor(numel(i)*Ts*fsys);
m  = round(nper/(fsys*Ts));
if m >= 8 && nper >= 2
    x = i(1:m);  X = abs(fft(x))/m;
    df = 1/(m*Ts);
    b1 = round(fsys/df)+1; b3 = round(3*fsys/df)+1; b5 = round(5*fsys/df)+1;
    f.h3 = X(b3)/max(X(b1),eps);  f.h5 = X(b5)/max(X(b1),eps);
else
    f.h3 = 0; f.h5 = 0;
end
f.arc_frac = mean(d.alive(k));
f.ign_rate = d.n_ign / max(d.t(end), eps);
f.flashover = double(d.flashover);
end
