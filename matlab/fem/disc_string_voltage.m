function S = disc_string_voltage(P, o)
%DISC_STRING_VOLTAGE Dry-clean voltage distribution in a cap-and-pin disc string
%   (capacitance-ladder equivalent circuit).
%
%   Each disc has self capacitance C, each connection node has capacitance to ground
%   (tower) Ce and to the conductor (line) Ch. KCL for node k (1 = conductor side):
%     C(V_{k-1}-V_k) + C(V_{k+1}-V_k) + Ce(0-V_k) + Ch(1-V_k) = 0
%   V_0 = 1 (conductor), V_n = 0 (tower). A corona ring increases Ch.
%
%   Output: S.share (voltage share of each disc, from the conductor side), S.eff
%   (string efficiency = 1/(n*max share)), S.stress (n*max share, uniform = 1)

if nargin < 2, o = struct(); end
d = struct('C',40e-12,'Ce',4e-12,'Ch',0.6e-12,'ring',false,'Ch_ring',6e-12);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o,f{k}) || isempty(o.(f{k})), o.(f{k}) = d.(f{k}); end
end
if contains(P.design,'fog'), o.C = 1.1*o.C; end      % larger diameter
n  = P.n_units;
Ch = o.Ch; if o.ring, Ch = o.Ch_ring; end

% Internal nodes 1..n-1 (node 0 = conductor, node n = tower)
m = n - 1;
A = zeros(m); b = zeros(m,1);
for k = 1:m
    % The Ch part of 2C+Ce+Ch decreases with distance (nodes near the conductor get more)
    chk = Ch * (m - k + 1)/m;
    cek = o.Ce;
    A(k,k) = 2*o.C + cek + chk;
    if k > 1, A(k,k-1) = -o.C; else, b(k) = b(k) + o.C*1; end
    if k < m, A(k,k+1) = -o.C; end
    b(k) = b(k) + chk*1;
end
V = [1; A\b; 0];
S.share  = -diff(V);              % disc voltage shares (from the conductor side)
S.stress = n*max(S.share);
S.eff    = 1/S.stress;
S.V      = V;
end
