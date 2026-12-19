function S = sobol_indices(f, k, N, seed, nboot)
%SOBOL_INDICES Variance-based global sensitivity (Sobol) indices.
%
%   f     : U [n x k] (unit cube) -> Y [n x 1] function (vectorized/parallel)
%   k     : number of inputs;  N : base sample size (N*(k+2) evaluations in total)
%   Sampling: scrambled Sobol sequence (2k dimensions) -> A, B matrices,
%   AB_i = A with its i-th column taken from B.
%   Estimators (Saltelli et al. 2010):
%     S1_i = mean(fB .* (fABi - fA)) / V            (first order)
%     ST_i = mean((fA - fABi).^2) / (2V)            (total effect, Jansen)
%   Confidence intervals: bootstrap over N rows (95%).
%
%   Output S: S1, ST, S1_ci [k x 2], ST_ci [k x 2], V, YA (outputs of sample A), UA

if nargin < 4 || isempty(seed), seed = 1; end
if nargin < 5, nboot = 300; end
rng(seed);
ss = scramble(sobolset(2*k, 'Skip', 1024), 'MatousekAffineOwen');
X = net(ss, N);
A = X(:,1:k);  B = X(:,k+1:end);
U = [A; B; zeros(N*k, k)];
for i = 1:k
    ABi = A;  ABi(:,i) = B(:,i);
    U(2*N + (i-1)*N + (1:N), :) = ABi;
end
Y = f(U);
fA = Y(1:N);  fB = Y(N+1:2*N);
fAB = reshape(Y(2*N+1:end), N, k);

[S.S1, S.ST, S.V] = est(fA, fB, fAB);
rng(seed + 7);
b1 = zeros(nboot, k);  bT = b1;
for b = 1:nboot
    ix = randi(N, N, 1);
    [b1(b,:), bT(b,:)] = est(fA(ix), fB(ix), fAB(ix,:));
end
S.S1_ci = prctile(b1, [2.5 97.5])';
S.ST_ci = prctile(bT, [2.5 97.5])';
S.YA = fA;  S.UA = A;  S.N = N;
end

function [S1, ST, V] = est(fA, fB, fAB)
V  = var([fA; fB], 1);
f0 = mean([fA; fB]);
S1 = mean((fB - f0) .* (fAB - fA), 1) / V;     % centering: E[fAB-fA]=0, reduces variance
ST = mean((fA - fAB).^2, 1) / (2*V);
end
