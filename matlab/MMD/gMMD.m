function out = gMMD(T1, S1, T2, S2, params)
%GMMD  Gated MMD: the gated explainable decision tree on separable coordinates.
%
%   OUT = GMMD(T1, S1, T2, S2, PARAMS) implements the decision architecture of
%   the PMD manuscript.  A single GATE -- the joint MMD carrying the separable
%   tensor-product kernel -- asks at full ALPHA whether a discrepancy exists at
%   all.  Only if it rejects do the marginals run, at ALPHA/2 each, to say
%   which component owns it.  If neither does, the leaf is FTE ("failed to
%   explain"): the coupling channel is assigned H_C = 0 BY ELIMINATION rather
%   than tested.
%
%   All three channels read ONE pair of Gram matrices:
%
%       K_h = h(t_i, t_j),   K_q = q(l_i, l_j),   K_f = K_h .* K_q
%
%   the Hadamard product being the finite realization of the tensor-product
%   kernel on PAIRED observations -- the separable shape tensor delivers one
%   (t, l) per curve, so only the diagonal of the Kronecker product is ever
%   populated.  This is why the gate costs no kernel evaluations.
%
%   IMPORTANT (scaling): the factorization K_f = K_h .* K_q is exact only
%   under PER-FACTOR bandwidths.  Calling a joint MMD on concatenated [T; S]
%   coordinates with the median heuristic -- as pMMD's tst == 3 branch does --
%   computes a single ISOTROPIC bandwidth on the product domain and silently
%   forfeits the factorization.  This routine resolves sigma_t and sigma_s
%   separately, exactly as the two marginal tests would, and reuses them
%   everywhere.
%
%   Inputs:
%     T1, S1 - (r x N1) and (d(d+1)/2 x N1) undulation and scale coordinates
%              for ensemble 1 (the reference).
%     T2, S2 - The same for ensemble 2.
%     params - Struct with fields:
%                .alpha    - TOTAL significance level (default 0.05).  The
%                            gate spends all of it; the marginals split it
%                            Bonferroni-wise at alpha/2 each.  Unlike pMMD,
%                            the correction is applied HERE -- do NOT
%                            pre-halve it.
%                .shuff    - Permutation draws B per calibration pass
%                            (default 1000).
%                .stnd     - Standardize each block against ensemble 1,
%                            N-1 denominator (default false).
%                .sig_t    - Undulation bandwidth; -1 selects the pooled
%                            median heuristic (default -1).
%                .sig_s    - Scale bandwidth; -1 as above (default -1).
%                .seed     - Base seed (default 42).  Channels use distinct
%                            offsets so no two share a permutation stream.
%                .audit    - Run the per-ensemble HSIC audit on the FTE leaf
%                            (default false).  The audit is a diagnostic, not
%                            a step of the decision, and costs two further
%                            calibration passes.
%                .verbose  - Print the descent (default true).
%                .nml_dist - Distance for the Gram matrices (default
%                            'squaredeuclidean', i.e. EXACT).
%
%   Outputs:
%     out - Struct with fields:
%             .H            Aggregate decision: 1 = FTR (no discrepancy),
%                           0 = reject.
%             .leaf         'no_discrepancy' | 'explained' | 'FTE'.
%             .explanation  Human-readable attribution.
%             .gate         Struct for the joint channel (.testStat,
%                           .thresh, .pval, .reject, .witX, .witY).
%             .H_t, .H_l    1/0 marginal decisions, 1 = FTR.  Empty when the
%                           gate did not fire.
%             .marginals    Struct array of the two marginal channels, or
%                           empty when the gate did not fire.
%             .H_C          0 when deduced on the FTE leaf, else empty.
%             .H_C_deduced  True when H_C was assigned rather than measured.
%             .audit        Per-ensemble HSIC results, or empty.
%             .audit_consistent  Empty unless the audit ran; false flags a
%                           finite-sample error -- the FTE leaf predicts at
%                           least one ensemble rejects independence.
%             .passes       Calibration passes actually spent (audit excluded).
%             .audit_passes Passes spent on the audit.
%             .sigma_t, .sigma_s  The bandwidths used.
%
%   Decision convention:
%     H, H_t and H_l follow the pMMD/decision_land convention -- 1 means FAIL
%     TO REJECT (accept), 0 means reject.  This is the INVERSE of the .reject
%     flag carried inside the per-channel structs, which is the raw
%     pval <= alpha test.  Both are reported because the tree is stated in
%     terms of hypotheses while the channels are stated in terms of tests.
%
%   Notes:
%     - The FTE leaf is a DISJUNCTION -- a pure-coupling discrepancy, OR a
%       marginal discrepancy below the power of the marginal tests -- because
%       it rests on one controlled rejection and two uncontrolled failures to
%       reject.  Never report it as an unqualified coupling verdict.
%     - Per-coordinate standardization acts on disjoint coordinate blocks and
%       so commutes with the split: stnd = true does not break the identity
%       K_f = K_h .* K_q.
%     - Unlike mmdTestBoot, the default distance here is EXACT
%       ('squaredeuclidean'), not 'fastsquaredeuclidean'.  The gated tree's
%       contract is that the factorization holds exactly, and the fast Gram
%       expansion |a|^2+|b|^2-2a.b is lossy precisely for near-coincident
%       points.  It is also unavailable in Octave.  Pass .nml_dist to override.
%     - MATLAB and Python seed INDEPENDENTLY: a matching .seed does not
%       produce matching permutations between the two languages, and is not
%       meant to.  The deterministic quantities (statistic, bandwidths, HSIC)
%       do agree.  See docs/mmd-conventions.md section 7.
%
%   Example:
%     params.alpha = 0.05; params.shuff = 2000; params.audit = true;
%     out = gMMD(SST1.gr_coords, SST1.spd_coords, SST2.gr_coords, SST2.spd_coords, params);
%     disp(out.explanation);
%
%   See also:
%     mmdFromGram, hsicTest, pMMD, mmdTestBoot, shapemmd
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%   MATLAB twin of evie.mmd.gmmd.  Conventions: docs/mmd-conventions.md.

%% Defaults
if nargin < 5 || isempty(params), params = struct(); end
alpha    = local_field(params, 'alpha',    0.05);
shuff    = local_field(params, 'shuff',    1000);
stnd     = local_field(params, 'stnd',     false);
sig_t    = local_field(params, 'sig_t',    -1);
sig_s    = local_field(params, 'sig_s',    -1);
seed     = local_field(params, 'seed',     42);
audit    = local_field(params, 'audit',    false);
verbose  = local_field(params, 'verbose',  true);
distance = local_field(params, 'nml_dist', 'squaredeuclidean');

%% Validation
if ~(alpha > 0 && alpha < 1)
    error('gMMD:badAlpha', 'alpha must be in (0,1), got %g.', alpha);
end

N1 = size(T1,2); N2 = size(T2,2);
if size(S1,2) ~= N1 || size(S2,2) ~= N2
    error('gMMD:unpairedBlocks', ...
        ['Undulation and scale blocks must carry the same number of ' ...
         'observations: got T1 %dx%d, S1 %dx%d, T2 %dx%d, S2 %dx%d.  The ' ...
         'pairing is what makes K_f = K_h .* K_q the realization of the ' ...
         'tensor-product kernel.'], ...
        size(T1,1), size(T1,2), size(S1,1), size(S1,2), ...
        size(T2,1), size(T2,2), size(S2,1), size(S2,2));
end

rng(seed);

%% One standardization, one bandwidth per factor, three Grams
% Coordinates arrive as (dim x N); the MMD routines want (N x dim).
[Xt, Yt] = local_standardize(T1', T2', stnd);
[Xs, Ys] = local_standardize(S1', S2', stnd);

sigma_t = local_bandwidth(Xt, Yt, sig_t);
sigma_s = local_bandwidth(Xs, Ys, sig_s);

Zt = [Xt; Yt];
Zs = [Xs; Ys];

Kh = exp(-pdist2(Zt, Zt, distance) / sigma_t^2);
Kq = exp(-pdist2(Zs, Zs, distance) / sigma_s^2);
Kf = Kh .* Kq;                      % Hadamard; Schur product theorem => PSD

%% Result skeleton
out = struct();
out.H = []; out.leaf = ''; out.explanation = '';
out.gate = []; out.H_t = []; out.H_l = []; out.marginals = [];
out.H_C = []; out.H_C_deduced = false;
out.audit = []; out.audit_consistent = [];
out.passes = 0; out.audit_passes = 0;
out.sigma_t = sigma_t; out.sigma_s = sigma_s;

%% The gate: does a discrepancy exist at all?
if verbose
    fprintf('Gate: joint MMD from K_f = K_h .* K_q at alpha = %g\n', alpha);
end

gateParams = struct('shuff', shuff, 'seed', seed + 2);
[gs, gt, gp, gr, gwx, gwy] = mmdFromGram(Kf, N1, N2, alpha, gateParams);
out.gate = struct('testStat', gs, 'thresh', gt, 'pval', gp, ...
                  'reject', gr, 'witX', gwx, 'witY', gwy);
out.passes = 1;

if ~gr
    out.H = 1;
    out.leaf = 'no_discrepancy';
    out.explanation = 'no discrepancy (gate failed to reject)';
    if verbose
        fprintf('  FTR, MMD = %.6f, p = %.4f\n', gs, gp);
        fprintf('  -> H = 1, no discrepancy.  Marginals not consulted.\n');
    end
    return
end

if verbose
    fprintf('  REJECT, MMD = %.6f, p = %.4f\n', gs, gp);
    fprintf('  -> descend to marginals at alpha/2 = %g\n', alpha/2);
end

%% Localize: which component owns it?
% The marginals reuse Kh and Kq -- no kernel is re-evaluated.  Seeds mirror
% pMMD's per-channel offset (seed + tst - 1), so the two channels never share
% a permutation stream.
margAlpha = alpha / 2;

margParams = struct('shuff', shuff, 'seed', seed);
[ts, tt, tp, tr, twx, twy] = mmdFromGram(Kh, N1, N2, margAlpha, margParams);

margParams.seed = seed + 1;
[ls, lt, lp, lr, lwx, lwy] = mmdFromGram(Kq, N1, N2, margAlpha, margParams);

out.marginals = struct( ...
    'name',     {'undulation', 'scale'}, ...
    'testStat', {ts, ls}, ...
    'thresh',   {tt, lt}, ...
    'pval',     {tp, lp}, ...
    'reject',   {tr, lr}, ...
    'sigma',    {sigma_t, sigma_s}, ...
    'witX',     {twx, lwx}, ...
    'witY',     {twy, lwy});
out.passes = out.passes + 2;

if verbose
    fprintf('  undulation: MMD = %.6f, p = %.4f\n', ts, tp);
    fprintf('  scale:      MMD = %.6f, p = %.4f\n', ls, lp);
end

% 1 = fail to reject (the pMMD/decision_land convention), 0 = reject.
H_t = double(~tr);
H_l = double(~lr);
out.H_t = H_t;
out.H_l = H_l;
out.H = 0;

if bitand(H_t, H_l) == 0
    owners = {};
    if H_t == 0, owners{end+1} = 'undulation'; end
    if H_l == 0, owners{end+1} = 'scale'; end
    if numel(owners) == 1
        owned = owners{1};
    else
        owned = [owners{1} ' and ' owners{2}];
    end
    out.leaf = 'explained';
    out.explanation = ['discrepancy explained by the ' owned ' marginal(s)'];
    if verbose
        fprintf('  -> H = 0, %s.\n', out.explanation);
    end
    return
end

%% FTE: the marginals failed to explain a certified discrepancy
out.leaf = 'FTE';
out.H_C = 0;
out.H_C_deduced = true;
out.explanation = ['pure-coupling discrepancy, or a marginal discrepancy ' ...
                   'below the power of the marginal tests'];
if verbose
    fprintf('  -> FTE: neither marginal explains the certified discrepancy.\n');
    fprintf('     H_C = 0 deduced, not tested.\n');
end

if audit
    aRef = hsicTest(Kh(1:N1,1:N1),         Kq(1:N1,1:N1),         alpha, shuff, seed + 3);
    aQry = hsicTest(Kh(N1+1:end,N1+1:end), Kq(N1+1:end,N1+1:end), alpha, shuff, seed + 4);
    out.audit = struct('ensemble_1', aRef, 'ensemble_2', aQry);
    out.audit_passes = 2;
    out.audit_consistent = aRef.reject || aQry.reject;

    if verbose
        fprintf('     audit HSIC_1 = %.6g (p = %.4f), HSIC_2 = %.6g (p = %.4f)\n', ...
                aRef.stat, aRef.pval, aQry.stat, aQry.pval);
        if ~out.audit_consistent
            fprintf(['     WARNING: neither ensemble rejects independence; the ' ...
                     'FTE leaf is\n     internally inconsistent -- report a ' ...
                     'finite-sample error (Type I at\n     the gate, or Type II ' ...
                     'at the marginals).\n']);
        end
    end
end

end

%% ------------------------------------------------------------------------
function val = local_field(params, name, default)
%LOCAL_FIELD  Struct field with a default.
if isfield(params, name) && ~isempty(params.(name))
    val = params.(name);
else
    val = default;
end
end

%% ------------------------------------------------------------------------
function [X, Y] = local_standardize(X, Y, stnd)
%LOCAL_STANDARDIZE  Shared standardization convention (docs section 1).
%   Reference is X (the FIRST ensemble); the mean is taken to be 0 because SST
%   coordinates are naturally centered; the scale is std(X,0,1), the N-1
%   denominator that NumPy spells ddof=1.  Zero or non-finite scales map to 1.
if ~stnd
    return
end

if size(X,1) > 1
    sigma = std(X, 0, 1);
else
    % A single observation has no sample std; the guard below maps it to 1.
    sigma = zeros(1, size(X,2));
end

sigma(~isfinite(sigma) | sigma == 0) = 1;

X = X ./ sigma;
Y = Y ./ sigma;
end

%% ------------------------------------------------------------------------
function scale = local_bandwidth(X, Y, sig)
%LOCAL_BANDWIDTH  Median heuristic over the POOLED sample (docs section 2).
if sig ~= -1
    scale = sig;    % an explicitly supplied bandwidth, used verbatim
    return
end

Z = [X; Y];
size1 = size(Z,1);
if size1 > 1000
    idx = randsample(size1, 1000);   % without replacement
    Zmed = Z(idx,:);
else
    Zmed = Z;
end

sqdists = pdist(Zmed, 'squaredeuclidean');
scale = sqrt(median(sqdists));

if scale == 0
    scale = 1;
    warning('gMMD:zeroMedian', 'Median distance is zero, using scale = 1.');
end
end
