function out = hsicTest(Kh, Kq, alpha, shuff, seed)
%HSICTEST  Within-ensemble HSIC independence test from two precomputed Grams.
%
%   OUT = HSICTEST(KH, KQ, ALPHA, SHUFF, SEED) tests whether the two factors
%   are independent WITHIN a single ensemble, reading the Gram blocks the
%   gate and the marginals have already built.
%
%   This audits the FTE leaf of gMMD.  The corollary on implicit coupling
%   attribution says the two ensembles cannot BOTH carry independent (t, l),
%   so a pure-coupling verdict predicts that at least one per-ensemble HSIC
%   rejects.  If neither does at adequate power, the leaf is internally
%   inconsistent and should be reported as a finite-sample error -- a Type I
%   at the gate, or a Type II at the marginals.
%
%   The statistic is the biased estimator
%
%       HSIC = tr(Kh H Kq H) / n^2,     H = I - (1/n) 11'
%
%   computed on ONE ensemble: pass the principal blocks Kh(E,E), Kq(E,E).
%   No kernel is evaluated.
%
%   Inputs:
%     Kh, Kq - (n x n) within-ensemble Gram blocks for the two factors, in
%              the SAME observation ordering.  The pairing is the whole
%              content of the test; misaligned blocks silently test nothing.
%     alpha  - Significance level for this audit (default 0.05).
%     shuff  - Number of permutation draws B (default 1000).
%     seed   - Seed for the permutation stream (default 42).
%
%   Outputs:
%     out - Struct with fields:
%             .stat   - HSIC statistic.
%             .thresh - ceil((1-alpha)(B+1))-th order statistic of the null.
%             .pval   - Exact permutation p-value, (1 + b)/(1 + B).
%             .reject - Logical; true iff pval <= alpha.
%
%   Notes:
%     - The null permutes the PAIRING inside the ensemble: one permutation
%       applied to the rows and columns of Kq only, with Kh held fixed.
%       Unlike the rank transform a copula test would need, this leaves the
%       observations exchangeable, so the null is exactly valid.
%     - Double-centering is done by row/column mean subtraction rather than
%       by forming H, which is the same operation at O(n^2) instead of
%       O(n^3).
%     - tr(Kh H Kq H) = sum((H Kh H) .* (H Kq H)) because both centered
%       matrices are symmetric; the elementwise form avoids the product.
%
%   Example:
%     a = hsicTest(Kh(1:N1,1:N1), Kq(1:N1,1:N1), 0.05, 2000, 7);
%     if a.reject, disp('factors are dependent within ensemble 1'); end
%
%   See also:
%     gMMD, mmdFromGram, mmdTestBoot
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%   MATLAB twin of evie.mmd.hsic_test.

%% Defaults and validation
if nargin < 3 || isempty(alpha), alpha = 0.05; end
if nargin < 4 || isempty(shuff), shuff = 1000; end
if nargin < 5 || isempty(seed),  seed  = 42;   end

if ndims(Kh) ~= 2 || size(Kh,1) ~= size(Kh,2) %#ok<ISMAT>
    error('hsicTest:notSquare', 'Kh must be square; got %dx%d.', ...
          size(Kh,1), size(Kh,2));
end
if ~isequal(size(Kh), size(Kq))
    error('hsicTest:shapeMismatch', ...
          'Kh and Kq must be identically shaped; got %dx%d and %dx%d.', ...
          size(Kh,1), size(Kh,2), size(Kq,1), size(Kq,2));
end

n = size(Kh,1);
if n < 3
    error('hsicTest:tooFewObs', 'HSIC needs at least 3 observations, got %d.', n);
end

rng(seed);

%% Observed statistic
KhC = local_center(Kh);
stat = sum(sum(KhC .* local_center(Kq))) / n^2;

%% Permutation null: permute the pairing, Kh held fixed
% Indices drawn on the client, before the loop, for the same pool-independence
% reason as mmdFromGram / mmdTestBoot.
permIdx = zeros(n, shuff, 'uint32');
for whichSh = 1:shuff
    [~,ord] = sort(rand(n,1));
    permIdx(:,whichSh) = uint32(ord);
end

null = zeros(shuff,1);
parfor whichSh = 1:shuff
    p = double(permIdx(:,whichSh));
    null(whichSh) = sum(sum(KhC .* local_center(Kq(p,p)))) / n^2;
end

%% Threshold and exact p-value
nullSorted = sort(null);
k = min(max(ceil((1-alpha)*(shuff+1)), 1), shuff);

out = struct();
out.stat   = stat;
out.thresh = nullSorted(k);
out.pval   = (1 + sum(null >= stat)) / (1 + shuff);
out.reject = out.pval <= alpha;

end

%% ------------------------------------------------------------------------
function Kc = local_center(K)
%LOCAL_CENTER  Double-centering H K H via row/column mean subtraction.
Kc = K - mean(K,1) - mean(K,2) + mean(K(:));
end
