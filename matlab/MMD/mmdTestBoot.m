function [testStat,thresh,params,pval,witX,witY] = mmdTestBoot(X,Y,alpha,params)
%MMDTESTBOOT  Two-sample MMD test with a bootstrap permutation null.
%
%   [TESTSTAT, THRESH, PARAMS, PVAL] = MMDTESTBOOT(X,Y,ALPHA,PARAMS)
%   performs a non-parametric two-sample test asking whether X and Y
%   were drawn from the same distribution.  The test statistic is the
%   square-root of the biased MMD estimator computed with a Gaussian
%   RBF kernel.  A permutation null distribution is constructed by
%   shuffling the pooled kernel matrix PARAMS.shuff times; the
%   (1-ALPHA)-quantile of that distribution is returned as the
%   threshold and the empirical p-value is also returned.
%
%   Inputs:
%     X      - (m x d) data matrix; each row is an i.i.d. draw from p.
%     Y      - (n x d) data matrix; each row is an i.i.d. draw from q.
%     alpha  - Significance level (e.g., 0.05).
%     params - Struct of optional parameters:
%                .sig   - Gaussian kernel bandwidth.  Set to -1 to use
%                         the median-distance heuristic over up to 1000
%                         pooled samples.
%                .shuff - Number of bootstrap permutations (e.g., 5000).
%                .stnd  - Logical flag.  When true the columns are
%                         standardised to zero mean and unit variance
%                         using X as the reference.
%                .seed  - Seed for the permutation draws.  Defaults to 42
%                         when absent, which reproduces the historical
%                         behaviour.  Give DISTINCT seeds to distinct
%                         channels of a multi-test procedure so they do not
%                         share a permutation stream.
%
%   Outputs:
%     testStat - Scalar MMD test statistic
%                (sqrt(mean(Kxx) + mean(Kyy) - 2*mean(Kxy))).
%     thresh   - Critical value from the permutation null, taken as the
%                ceil((1-alpha)*(shuff+1))-th order statistic so that it
%                agrees with the p-value convention below.
%     params   - Input params enriched with the computed bandwidth
%                when the median heuristic was used.
%     pval     - Exact permutation p-value, (1 + #{null >= testStat})/(1 + shuff).
%
%   Scaling conventions (these must match evie/mmd/mmd.py exactly):
%     - Standardization uses X (the FIRST ensemble) as the reference, with
%       mean taken to be 0 (coordinates are naturally centered) and scale
%       std(X,0,1), i.e. the N-1 denominator.  The Python port mirrors this
%       with ddof=1.
%     - The bandwidth heuristic is the median over the POOLED [X;Y] sample,
%       subsampled to 1000 points without replacement when larger, and is
%       sqrt(median(squared distances)).
%     - The kernel is exp(-d^2/scale^2).  There is NO factor of 1/2 in the
%       exponent; a kernel written exp(-d^2/(2*s^2)) corresponds to
%       s = scale/sqrt(2).  Check this before quoting a bandwidth.
%     - The estimator is the BIASED (V-statistic) MMD^2, full block means
%       including the diagonal, clamped at 0 before the square root.
%
%   Notes:
%     - The RNG is seeded from params.seed (default 42).  The permutation
%       indices are drawn on the client BEFORE the parfor, because parfor
%       workers carry independent RNG streams that the client's seed does not
%       reach; seeding at entry alone was reproducible only when no parallel
%       pool was running.  Results are now identical with or without a pool.
%     - The permutation loop over .shuff shuffles is executed with parfor.
%     - Squared Euclidean distances for the KERNEL use 'fastsquaredeuclidean'
%       (the Gram expansion, faster but lossy for near-coincident points),
%       while the median heuristic above uses exact 'squaredeuclidean'.  The
%       Python port uses exact distances in both places, so small numerical
%       differences between the two implementations are expected here; this
%       approximation is also why the MMD^2 clamp below is needed.
%
%   Example:
%     rng(1);
%     X = randn(200,2);
%     Y = randn(200,2) + 0.5;
%     params.sig   = -1;
%     params.shuff = 5000;
%     params.stnd  = true;
%     [stat, thr, par, pval] = mmdTestBoot(X, Y, 0.05, params);
%
%   See also:
%     pMMD, shapemmd
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Seed the permutation draws.  Parametrized via params.seed; 42 is the
% historical default, so callers that do not set it keep the old behaviour.
% Distinct channels of a multi-test procedure MUST pass distinct seeds --
% otherwise every channel reuses one permutation stream (see pMMD.m).
if isfield(params,'seed') && ~isempty(params.seed)
    seed = params.seed;
else
    seed = 42;
end
rng(seed);

m=size(X,1); n=size(Y,1); % samples sizes

%% Standardize
if isfield(params,'stnd')
    if params.stnd
        disp('Standardizing coordinates ...')
        % Standardization for consistency over differnt dimension submanifolds
        % ---> use first input, X, as reference
        % mu    = mean(X,1); % Matlab's convention
        mu = 0; % coordinates are naturally centered by definition
        sigma = std(X,0,1);
        sigma0 = sigma;
        sigma0(sigma0==0) = 1;

        X = (X - mu)./sigma0;
        Y = (Y - mu)./sigma0;
    end
end

%% Compute kernel scale hueristic ('optimal' scale)
if params.sig == -1
    Z = [X;Y];  % aggregate all samples
    % Z = X; % matlab's convention

    size1=size(Z,1);
    if size1 > 1000
      idx = randsample(size1,1000); % matlab's convention (without replacement)
      Zmed = Z(idx,:);
    else
      Zmed = Z;
    end
    sqdists = pdist(Zmed,'squaredeuclidean'); scale = sqrt(median(sqdists));
    % scale = median(vecnorm(Zmed,2,2)); % radial distances only

    if scale == 0
        scale = 1;
        warning('mmdTestBoot:zeroMedian', ...
                'Median distance is zero, using scale = 1.');
    end

    % assign scale
    params.sig = scale;
else
    % An explicitly supplied bandwidth.  Previously `scale` was assigned only
    % inside the branch above while the kernel below used it unconditionally,
    % so passing params.sig ~= -1 errored on an undefined variable.  Reusing a
    % known bandwidth is required by gMMD, where the joint Gram must be built
    % from the SAME per-factor bandwidths as the marginals for
    % K_f = K_h .* K_q to hold.
    scale = params.sig;
end

%% Approximate kernel with 'fast' squared Euclidean distances
if isfield(params,'nml_dist')
    distance = params.nml_dist;
else
    distance = 'fastsquaredeuclidean'; % not available in Octave
end
K = @(x) exp(-x/(scale^2)); % Matlab's kernel
% K = @(x) exp(-x/(2*scale^2)); % typically there is a factor of 2?

kxx = K(pdist2(X,X,distance));
kyy = K(pdist2(Y,Y,distance));
kxy = K(pdist2(X,Y,distance));

% Witness function evaluations at distinct data centers
witX = sum(kxx, 2)/m - sum(kxy, 2)/n;
witY = sum(kxy, 1)'/m - sum(kyy, 2)/n;

% Clamp MMD^2 to >= 0 before sqrt: the biased estimator can be slightly
% negative from floating-point roundoff when the two ensembles are nearly
% identical.  Without the clamp MATLAB returns a complex value (Octave a
% complex value too) and the downstream pval = mean(MMDrnd >= testStat)
% comparison silently fails (mixed real/complex compare), spuriously
% flagging the cell as significant.  See evie.mmd.mmd_test_boot for the
% Python parity.
testStat = sqrt(max(0, mean(mean(kxx)) + mean(mean(kyy)) - 2*mean(mean(kxy))));

%% Permute to determine threshold
Kz = [kxx kxy; kxy' kyy];

% Permutation indices are drawn HERE, on the client, rather than inside the
% parfor body.  Workers carry their own RNG streams and the client's seed does
% not propagate to them, so seeding once at entry made the loop reproducible
% only when no parallel pool happened to be running.  Drawing the indices up
% front makes the result independent of the pool state and of whether parfor
% degrades to a serial for (as it does without the toolbox, and in Octave).
% Generation is O((m+n)log(m+n)) per draw against O((m+n)^2) for the block
% averaging below, so it costs nothing measurable; the index array is smaller
% than Kz itself whenever shuff <= m+n.
permIdx = zeros(m+n, params.shuff, 'uint32');
for whichSh = 1:params.shuff
    [~,ord] = sort(rand((m+n),1));
    permIdx(:,whichSh) = uint32(ord);
end

MMDrnd = zeros(params.shuff,1);
parfor whichSh=1:params.shuff
    % permute randomly (indices fixed above, so this is pool-independent)
    indShuff = double(permIdx(:,whichSh));
    % shuffle kernel
    KzShuff = Kz(indShuff,indShuff);
    % take random sub-blocks
    kxx_shuff = KzShuff(1:m,1:m);
    kyy_Shuff = KzShuff(m+1:(m+n),m+1:(m+n));
    kxy_Shuff = KzShuff(1:m,m+1:(m+n));
    % compute random MMD value
    % Clamp MMD^2 to >= 0 (see testStat note above).
    MMDrnd(whichSh) = sqrt(max(0, mean(mean(kxx_shuff)) + mean(mean(kyy_Shuff)) - 2*mean(mean(kxy_Shuff))));
end

% Critical value, taken consistently with the p-value convention below.
MMDrnd = sort(MMDrnd);
k = min(max(ceil((1-alpha)*(params.shuff+1)), 1), params.shuff);
thresh = MMDrnd(k);

% Exact permutation p-value, (1 + b)/(1 + B) with b = #{null >= observed}.
% Convention of Phipson & Smyth (2010), "Permutation P-values Should Never Be
% Zero", Stat. Appl. Genet. Mol. Biol. 9(1):39; proved exactly valid for
% randomly drawn permutations by Hemerik & Goeman (2018), TEST 27:811-825.
% The observed statistic is itself one of the B+1 values realizable under
% exchangeability, so it belongs in the reference set.  The previous
% mean(MMDrnd >= testStat) understated p by about 1/B, admitted an impossible
% p-value of exactly 0, and was anti-conservative rather than exact.
pval = (1 + sum(MMDrnd >= testStat)) / (1 + params.shuff);
