function [testStat, thresh, pval, reject, witX, witY] = mmdFromGram(Kz, m, n, alpha, params)
%MMDFROMGRAM  Two-sample MMD test read directly off a precomputed Gram matrix.
%
%   [TESTSTAT, THRESH, PVAL, REJECT, WITX, WITY] = MMDFROMGRAM(KZ, M, N,
%   ALPHA, PARAMS) runs the permutation MMD test on a pooled Gram matrix that
%   the caller has already built, instead of evaluating a kernel itself.
%
%   This is the block-average core shared by every channel of the gated tree.
%   Given KZ partitioned conformally with the two ensembles, the squared MMD is
%
%       mean(K^XX) + mean(K^YY) - 2 mean(K^XY),
%
%   and a permutation draw re-indexes KZ symmetrically and re-averages -- it
%   evaluates NO kernel.  Exposing this level is what lets gMMD build K_h, K_q
%   and K_f = K_h .* K_q once and share them across the gate, the marginals and
%   the HSIC audit.
%
%   Inputs:
%     Kz     - ((M+N) x (M+N)) pooled Gram matrix, first M rows/cols the
%              first ensemble.
%     m, n   - Ensemble sizes.
%     alpha  - Significance level for THIS channel.  Callers running several
%              channels are responsible for splitting the budget (gMMD does).
%     params - Struct with fields:
%                .shuff - Number of permutation draws B (default 1000).
%                .seed  - Seed for the permutation draws (default 42).
%                         Distinct channels MUST pass distinct seeds.
%
%   Outputs:
%     testStat - MMD statistic (square-root form, clamped at 0 first).
%     thresh   - Critical value: the ceil((1-alpha)(B+1))-th order statistic
%                of the null draws, consistent with the p-value below.
%     pval     - Exact permutation p-value, (1 + #{null >= obs})/(1 + B).
%     reject   - Logical; true iff pval <= alpha.  Note this is the RAW
%                rejection flag, NOT the pMMD 'rslt' convention (which is
%                inverted: rslt = 1 means fail to reject).
%     witX     - (M x 1) witness evaluations for the first ensemble.
%     witY     - (N x 1) witness evaluations for the second.
%
%   Conventions:
%     All of the scaling and p-value conventions are inherited from the Gram
%     matrix the caller supplies plus the permutation scheme below; see
%     docs/mmd-conventions.md, which both this file and evie/mmd/mmd.py are
%     written against.  The estimator is the BIASED (V-statistic) MMD^2, full
%     block means INCLUDING the diagonal, clamped at 0 before the square root
%     (a negative clamp matters: sqrt of a negative is complex in MATLAB and
%     the downstream >= comparison then silently misbehaves).
%
%   Notes:
%     - Permutation indices are drawn on the CLIENT, before the parfor, for
%       the same reason as in mmdTestBoot: workers carry independent RNG
%       streams that the client's seed never reaches, so seeding at entry
%       alone was reproducible only when no pool happened to be running.
%     - The witness vectors are the same block sums mmdTestBoot forms, so a
%       channel reading a shared Gram loses nothing relative to one that
%       built its own.
%
%   Example:
%     Kz = exp(-pdist2([X;Y],[X;Y],'squaredeuclidean')/scale^2);
%     p.shuff = 2000; p.seed = 7;
%     [stat, thr, pv, rej] = mmdFromGram(Kz, size(X,1), size(Y,1), 0.05, p);
%
%   See also:
%     gMMD, hsicTest, mmdTestBoot, pMMD
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%   MATLAB twin of evie.mmd.mmd_from_gram / _mmd_result_from_gram.

%% Defaults and validation
if nargin < 5 || isempty(params), params = struct(); end
if ~isfield(params,'shuff') || isempty(params.shuff)
    shuff = 1000;
else
    shuff = params.shuff;
end
if isfield(params,'seed') && ~isempty(params.seed)
    seed = params.seed;
else
    seed = 42;
end

total = m + n;
if size(Kz,1) ~= total || size(Kz,2) ~= total
    error('mmdFromGram:badGram', ...
          'Kz is %dx%d, expected %dx%d for m=%d, n=%d.', ...
          size(Kz,1), size(Kz,2), total, total, m, n);
end

rng(seed);

%% Observed statistic and witnesses
kxx = Kz(1:m, 1:m);
kyy = Kz(m+1:total, m+1:total);
kxy = Kz(1:m, m+1:total);

% Witness function evaluations at distinct data centers (mirrors mmdTestBoot).
witX = sum(kxx, 2)/m - sum(kxy, 2)/n;
witY = sum(kxy, 1)'/m - sum(kyy, 2)/n;

% Biased (V-statistic) estimator, clamped before the root.
testStat = sqrt(max(0, mean(mean(kxx)) + mean(mean(kyy)) - 2*mean(mean(kxy))));

%% Permutation null
% Indices drawn here, on the client, so the result is independent of pool
% state and of whether parfor degrades to a serial for (as it does in Octave).
permIdx = zeros(total, shuff, 'uint32');
for whichSh = 1:shuff
    [~,ord] = sort(rand(total,1));
    permIdx(:,whichSh) = uint32(ord);
end

MMDrnd = zeros(shuff,1);
parfor whichSh = 1:shuff
    indShuff = double(permIdx(:,whichSh));
    KzShuff = Kz(indShuff, indShuff);
    kxx_shuff = KzShuff(1:m, 1:m);
    kyy_shuff = KzShuff(m+1:total, m+1:total);
    kxy_shuff = KzShuff(1:m, m+1:total);
    MMDrnd(whichSh) = sqrt(max(0, mean(mean(kxx_shuff)) + mean(mean(kyy_shuff)) ...
                                  - 2*mean(mean(kxy_shuff))));
end

%% Threshold and exact p-value
MMDrnd = sort(MMDrnd);
k = min(max(ceil((1-alpha)*(shuff+1)), 1), shuff);
thresh = MMDrnd(k);

% Exact permutation p-value; Phipson & Smyth (2010), Hemerik & Goeman (2018).
pval = (1 + sum(MMDrnd >= testStat)) / (1 + shuff);
reject = pval <= alpha;

end
