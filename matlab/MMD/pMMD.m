function [rslt, testStat, thresh, wit1, wit2, pval] = pMMD(T1, S1, T2, S2, params)
%PMMД  Two-sample hypothesis test on product-manifold shape coordinates.
%
%   [RSLT, TESTSTAT, THRESH] = PMMД(T1,S1,T2,S2,PARAMS) compares two
%   shape ensembles represented in Grassmannian coordinates (T1, T2)
%   and SPD coordinates (S1, S2).  By default the function runs
%   separate MMD tests on each coordinate block; setting PARAMS.test
%   to 'gr' or 'spd' restricts the test to a single block.  The
%   underlying MMD routine is selected via PARAMS.version ('custom'
%   for the bootstrap implementation or 'matlab' for R2024b mmdtest).
%
%   [RSLT, TESTSTAT, THRESH, WIT1, WIT2, PVAL] = PMMД(...) also returns
%   each test's p-value, so a caller can store it.
%
%   Inputs:
%     T1     - (r x N1) Grassmannian normal coordinates for sample 1.
%     S1     - (3 x N1) SPD normal coordinates for sample 1.
%     T2     - (r x N2) Grassmannian normal coordinates for sample 2.
%     S2     - (3 x N2) SPD normal coordinates for sample 2.
%     params - Struct with fields controlling the test:
%                .alpha   - Significance level (default 0.05).
%                .version - 'custom' or 'matlab'.
%                .test    - 'gr' or 'spd' to run a single test;
%                           omit to run both.
%                .shuff   - Number of bootstrap permutations
%                           (custom version only).
%                Additional fields are forwarded to the chosen MMD routine.
%
%   Outputs:
%     rslt      - Logical row vector (length = number of tests).
%                 true  means fail to reject H0 (samples indistinguishable);
%                 false means H0 was rejected.
%     testStat  - Row vector of MMD statistics (square-root form).
%     thresh    - Row vector of decision thresholds: p-values when
%                 version is 'matlab', bootstrap percentiles when
%                 version is 'custom'.
%     wit1      - (N1 x nTests) witness function evaluations for sample 1.
%                 Empty when version is 'matlab' (not supported).
%     wit2      - (N2 x nTests) witness function evaluations for sample 2.
%                 Same conventions as wit1.
%     pval      - Row vector of p-values, one per test: mmdTestBoot's
%                 exact permutation p-value (1 + b)/(1 + B) when version
%                 is 'custom', mmdtest's when 'matlab'.  The test rejects
%                 when pval <= alpha, and the warning below fires when
%                 |pval - alpha| <= 1/(shuff + 1).  Unlike thresh, it
%                 means the same under both versions.
%
%   Outputs are ordered as PARAMS.test selects the tests: with 'spd'
%   alone, every output has one column, the SPD test's.
%
%   Notes:
%     - Test index 1 is Grassmannian only (undulation), index 2 is
%       SPD only (scale).  A joint test concatenates [T; S].
%     - The MATLAB implementation runs with UseParallel enabled.
%     - A numerical warning is issued when |p - alpha| <= 1/(params.shuff+1),
%       the resolution of the exact permutation p-value.
%     - Each channel is run with its own seed (params.seed + tst - 1) so the
%       marginal tests do not share a permutation stream.
%
%   Example:
%     params.alpha   = 0.05;
%     params.version = 'custom';
%     params.shuff   = 2000;
%     [rslt, stat, thr] = pMMD(T1, S1, T2, S2, params);
%
%   See also:
%     mmdTestBoot, shapemmd
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% pMMD Hypothesis test
rslt = zeros(1,2); testStat = zeros(1,2); thresh = zeros(1,2); pval = NaN(1,2);
N1 = size(T1,2); N2 = size(T2,2);
wit1 = zeros(N1,2); wit2 = zeros(N2,2);
% run both tests by default
test = 1:2; numel_tst = 2;
% or specify a user test
if isfield(params,'test')
    if strcmpi(params.test,'gr')
        numel_tst = 1; test = 1;
    elseif strcmpi(params.test,'spd')
        numel_tst = 1; test = 2;
    end
    rslt = zeros(1,numel_tst);
    testStat = zeros(1,numel_tst);
    thresh = zeros(1,numel_tst);
    pval = NaN(1,numel_tst);
    wit1 = zeros(N1,numel_tst); wit2 = zeros(N2,numel_tst);
end

% j is the output slot, tst the channel (1 Grassmannian, 2 SPD), which
% picks the coordinates and the seed.  They differ only for 'spd' alone,
% whose outputs have one column.
for j = 1:numel(test)
    tst = test(j);
    if tst == 1
        disp('Testing Grassmannian coords ... (undulation discrepancy)')
        % Grassmannian only
        C1 = T1; C2 = T2;

    elseif tst == 2
        disp('Testing SPD coords ... (scale discrepancy)')
        % SPD only
        C1 = S1; C2 = S2;

    elseif tst == 3
        disp('Testing joint coords ...')
        % WARNING: this concatenates the two blocks and lets mmdTestBoot pick
        % ONE isotropic median bandwidth over the product domain.  That is NOT
        % the separable tensor-product kernel: the factorization
        % K_f = K_h .* K_q holds only under PER-FACTOR bandwidths.  Use the
        % gated routine (gMMD.m here, evie.mmd.gmmd in Python), which resolves
        % sigma_t and sigma_s separately and builds K_f as the Hadamard
        % product, rather than this branch, for any joint test that must agree
        % with the marginals.
        % See docs/mmd-conventions.md section 9.
        C1 = [T1; S1]; C2 = [T2; S2];
    end

    %% Set parameters and run MMD routine
    if strcmpi(params.version,'custom')
        % Give each channel its own permutation stream.  mmdTestBoot seeds
        % from params.seed (default 42); without this offset every channel of
        % the loop would reuse one identical stream, so the marginal tests
        % would share randomness instead of being calibrated independently.
        % tst == 1 keeps seed 42, preserving the historical first-channel run.
        chanParams = params;
        if isfield(params,'seed') && ~isempty(params.seed)
            chanParams.seed = params.seed + tst - 1;
        else
            chanParams.seed = 42 + tst - 1;
        end
        % Gretton's implementation (custom)
        [testStat(j), thresh(j),~,p,wit1(:,j),wit2(:,j)] = mmdTestBoot(C1', C2', params.alpha, chanParams);
        pval(j) = p;
        % p-value criteria
        if p <= params.alpha
            disp(['Custom: REJECT NULL (p ~= q), MMD = ',num2str(testStat(j)),', p-val = ',num2str(p)]);
            rslt(j) = false;
        else
            disp(['Custom: ACCEPT (FAIL TO REJECT) NULL (p = q), MMD = ',num2str(testStat(j)),', p-val = ',num2str(p)]);
            rslt(j) = true;
        end
        % Resolution of the permutation p-value is 1/(shuff+1) under the
        % exact (1+b)/(1+B) convention used by mmdTestBoot.
        if abs(p - params.alpha) <= 1/(params.shuff+1)
            disp(['WARNING: Possibly too close to call ... |p - α| = ',num2str(abs(p - params.alpha))])
        end
    elseif strcmpi(params.version,'matlab')
        % Matlab implementation: 2024b
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % This implementation can give significantly different results than the
        % custom implementation. This is primarily due to standardizing or not
        % and the kernel scale parameter heuristic. For commercial reasons,
        % this version should be preferred for reproducibility.
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        Options=statset(UseParallel=true,UseSubstreams=true,Streams=RandStream("mlfg6331_64"));
        [MMDsqd, p, H] = mmdtest(C1',C2',Alpha=params.alpha,Options=Options);
        testStat(j) = sqrt(MMDsqd);
        pval(j) = p;
        % matlab does not return witness function evaluations
        wit1 = []; wit2 = [];
        % Print conclusion
        if H == 1
            disp(['MATLAB: REJECT NULL (p ~= q), MMD = ',num2str(testStat(j)),', p-val = ',num2str(p)]);
            rslt(j) = false;
            thresh(j) = p;
        elseif H == 0
            disp(['MATLAB: ACCEPT (FAIL TO REJECT) NULL (p = q), MMD = ',num2str(testStat(j)),', p-val = ',num2str(p)]);
            rslt(j) = true;
            thresh(j) = p;
        end
    end

end
