function out = ensemble_mcmc(logpost, z0, nstep, a)
%ENSEMBLE_MCMC Affine-invariant ensemble sampler (Goodman & Weare 2010,
%   "stretch move"; same algorithm as emcee). Walker halves are updated in turn;
%   the log-posterior evaluations of each half run in parallel with parfor.
%
%   logpost : z [1 x d] -> log p(z | data)  (-Inf outside the bounds)
%   z0      : [W x d] initial walkers (W even, W >= 2d)
%   nstep   : number of steps;  a : stretch parameter (default 2)
%
%   out.chain [nstep x W x d], out.lp [nstep x W], out.acc (acceptance rate)

if nargin < 4, a = 2; end
[W, d] = size(z0);
z = z0;  lp = zeros(W,1);
parfor k = 1:W, lp(k) = logpost(z0(k,:)); end
if any(~isfinite(lp)), error('Some of the initial walkers are invalid.'); end
chain = zeros(nstep, W, d);  LP = zeros(nstep, W);
nacc = 0;
half = {1:W/2, W/2+1:W};
t0 = tic;
for s = 1:nstep
    for h = 1:2
        S = half{h};  C = half{3-h};  nS = numel(S);
        zs = ((a - 1)*rand(nS,1) + 1).^2 / a;          % g(z) ~ 1/sqrt(z), [1/a, a]
        cj = z(C(randi(numel(C), nS, 1)), :);
        zp = cj + zs .* (z(S,:) - cj);
        lpn = zeros(nS,1);
        parfor k = 1:nS, lpn(k) = logpost(zp(k,:)); end
        logr = (d - 1)*log(zs) + lpn - lp(S);
        ok = log(rand(nS,1)) < logr;
        z(S(ok),:) = zp(ok,:);  lp(S(ok)) = lpn(ok);
        nacc = nacc + sum(ok);
    end
    chain(s,:,:) = z;  LP(s,:) = lp;
    if mod(s, max(1, round(nstep/10))) == 0
        fprintf('  MCMC step %d/%d, acceptance %.2f, %.0f s\n', s, nstep, nacc/(s*W), toc(t0));
    end
end
out.chain = chain;  out.lp = LP;  out.acc = nacc/(nstep*W);
end
