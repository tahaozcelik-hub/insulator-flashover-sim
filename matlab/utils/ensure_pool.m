function ensure_pool(nw)
%ENSURE_POOL Opens a process pool with up to nw workers (if none is open).
%   The published results were produced with 20 workers on a 20-core machine.
%   The worker count is capped at the number of physical cores; it does not
%   change the results (all random streams are seeded per task or drawn
%   outside parfor loops).
if nargin < 1, nw = 20; end
nw = max(1, min(nw, feature('numcores')));
p = gcp('nocreate');
if isempty(p) || p.NumWorkers < nw
    delete(p);
    c = parcluster('Processes');
    c.NumWorkers = max(c.NumWorkers, nw);
    parpool(c, nw);
end
end
