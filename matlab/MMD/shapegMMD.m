function [MMD, rslt, pvals, attribution, sigma_t, sigma_s, passes, auditGrid, ...
          SST1, SST2, X0, U_r] = shapegMMD(r_vals, nre_vals, X1, X2, params, stype)
%SHAPEGMMD  Gated decision tree over a grid of (r, n_re) values.
%
%   [MMD, RSLT, PVALS, ATTRIBUTION, ...] = SHAPEGMMD(R_VALS, NRE_VALS, X1, X2,
%   PARAMS, STYPE) sweeps the same (r, n_re) grid as SHAPEMMD -- the same
%   SST_TPCA call per n_re, the same feasibility cap r <= d*(n_re - d) -- and
%   differs in one respect only: the test at each grid point is GMMD, the
%   gated tree, rather than PMMD.
%
%   Inputs:
%     r_vals   - Candidate reduced dimensions.
%     nre_vals - Candidate landmark counts.
%     X1, X2   - Cell arrays of curves for the two ensembles.
%     params   - Struct forwarded to gMMD.  Key fields:
%                  .alpha - TOTAL significance level (default 0.05).
%                  .shuff - Permutation draws per calibration pass.
%                  .stnd  - Standardize against ensemble 1.
%                  .sig   - Bandwidth seed for BOTH factors; -1 selects the
%                           median heuristic for each SEPARATELY, which is
%                           what keeps K_f = K_h .* K_q exact.
%                  .seed  - Base permutation seed (default 42).
%                  .audit - Run the HSIC audit on FTE leaves (default false).
%                  .test  - IGNORED.  The gated tree always evaluates all
%                           three channels.
%     stype    - Spline type ('periodic', 'natural', 'clamped').
%
%   Outputs (channel order along dim 3 is [gate, t-marginal, l-marginal]):
%     MMD         - (n_r x n_nre x 3) statistics.  The marginal pages are NaN
%                   wherever the gate failed to reject, because the tree did
%                   not consult them -- that absence is information.
%     rslt        - (n_r x n_nre x 3) fail-to-reject flags, 1 = FTR.  Page 1
%                   is the AGGREGATE decision H, so rslt(:,:,1) feeds
%                   DECISION_LAND unchanged.
%     pvals       - (n_r x n_nre x 3) p-values.
%     attribution - (n_r x n_nre) categorical leaf code:
%                     0 no_discrepancy, 1 explained_t, 2 explained_l,
%                     3 explained_both, 4 FTE, -1 never visited.
%                   CATEGORICAL -- identities, not magnitudes.  Do not render
%                   on a sequential colormap.
%     sigma_t, sigma_s - (n_r x n_nre) per-factor bandwidths actually used.
%                   Part of the result, not a diagnostic: the factorization is
%                   exact only under per-factor bandwidths.
%     passes      - (n_r x n_nre) calibration passes spent, audit excluded:
%                   1 when the gate failed to reject, 3 when it fired.
%     auditGrid   - (n_r x n_nre) cell array of per-ensemble HSIC structs, or
%                   empty where the audit did not run.
%     SST1, SST2, X0, U_r - As SHAPEMMD returns, at the last feasible point.
%
%   Notes:
%     - params.alpha is the TOTAL budget.  gMMD spends it at the gate and
%       applies the alpha/2 Bonferroni split to the marginals ITSELF.  Do NOT
%       pre-halve it, or the marginals run at alpha/4.
%     - Unlike SHAPEMMD this routine opens no waitbar.  It is a headless
%       routine: the parity test runs it under Octave without a
%       display, where waitbar cannot be created.  Progress is printed.
%     - Attribution codes match evie.mmd.shapemmd's ATTR_* constants exactly;
%       check_gmmd_parity compares them between the two languages.
%
%   Example:
%     params.alpha = 0.05; params.shuff = 1000; params.sig = -1;
%     params.stnd = false; params.seed = 42; params.audit = true;
%     [MMD, rslt, ~, attr] = shapegMMD([5 10], [100 200], X1, X2, params, 'periodic');
%
%   See also:
%     gMMD, shapemmd, sst_tPCA, decision_land, hsicTest
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%   MATLAB twin of evie.mmd.shape_gmmd.

if nargin < 6 || isempty(stype), stype = 'periodic'; end

% Attribution codes -- must match evie.mmd.shapemmd.ATTR_*
ATTR_NO_DISCREPANCY = 0;
ATTR_EXPLAINED_T    = 1;
ATTR_EXPLAINED_L    = 2;
ATTR_EXPLAINED_BOTH = 3;
ATTR_FTE            = 4;

% sample sizes
N1 = numel(X1); N2 = numel(X2);

% ambient embedding dimension (2 planar, 3 space curves); the Grassmannian PGA
% component cap is dim Gr(d, n_re) = d*(n_re - d).
d = size(X1{1}, 2);

% Map the pipeline's single .sig onto gMMD's two per-factor bandwidths.  The
% grid params carry one .sig (shapemmd's convention); gMMD resolves sigma_t and
% sigma_s SEPARATELY, which is what keeps K_f = K_h .* K_q exact.  Without this
% an explicitly supplied bandwidth would be silently ignored and every cell
% would fall back to the median heuristic.
gparams = params;
if isfield(params,'sig') && ~isempty(params.sig)
    if ~isfield(gparams,'sig_t') || isempty(gparams.sig_t)
        gparams.sig_t = params.sig;
    end
    if ~isfield(gparams,'sig_s') || isempty(gparams.sig_s)
        gparams.sig_s = params.sig;
    end
end

n_r = length(r_vals); n_nre = length(nre_vals);

MMD   = NaN(n_r, n_nre, 3);
rslt  = NaN(n_r, n_nre, 3);
pvals = NaN(n_r, n_nre, 3);
attribution = -1 * ones(n_r, n_nre);
sigma_t = NaN(n_r, n_nre);
sigma_s = NaN(n_r, n_nre);
passes  = zeros(n_r, n_nre);
auditGrid = cell(n_r, n_nre);

SST1 = []; SST2 = []; X0 = []; U_r = [];

i_nre = 1;
for n_re = nre_vals
    i_r = 1;
    r_cap = d*(n_re - d);
    N = N1 + N2;

    % Sized for the largest r the column can serve, exactly as shapemmd:
    % cells above d(n_re - d) or N are skipped one by one, the rest tested.
    if any(r_vals <= min(r_cap, N))
        % Learn the fixed product submanifold once per n_re, exactly as
        % shapemmd does -- only the coordinate truncation changes across r.
        [SST1, SST2, X0, U_r, P0, L_r] = sst_tPCA(min([r_cap, max(r_vals), N]), ...
                                                  n_re, X1, X2, params, stype);
        for r = r_vals
            if r <= r_cap && r <= N
                disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
                disp(['                         (r = ',num2str(r), ', n = ',num2str(n_re),')'])
                disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')

                out = gMMD(SST1.gr_coords(1:min(r, end), :), SST1.spd_coords, ...
                           SST2.gr_coords(1:min(r, end), :), SST2.spd_coords, gparams);

                % Channel 1 is the gate; its FTR flag is the aggregate H.
                MMD(i_r,i_nre,1)   = out.gate.testStat;
                pvals(i_r,i_nre,1) = out.gate.pval;
                rslt(i_r,i_nre,1)  = out.H;

                if ~isempty(out.marginals)
                    MMD(i_r,i_nre,2)   = out.marginals(1).testStat;
                    MMD(i_r,i_nre,3)   = out.marginals(2).testStat;
                    pvals(i_r,i_nre,2) = out.marginals(1).pval;
                    pvals(i_r,i_nre,3) = out.marginals(2).pval;
                    rslt(i_r,i_nre,2)  = out.H_t;
                    rslt(i_r,i_nre,3)  = out.H_l;
                end

                % Categorical leaf code.  H_* == 0 means that marginal
                % rejected, i.e. it OWNS the discrepancy.
                if strcmp(out.leaf, 'no_discrepancy')
                    attribution(i_r,i_nre) = ATTR_NO_DISCREPANCY;
                elseif strcmp(out.leaf, 'FTE')
                    attribution(i_r,i_nre) = ATTR_FTE;
                else
                    t_owns = (out.H_t == 0);
                    l_owns = (out.H_l == 0);
                    if t_owns && l_owns
                        attribution(i_r,i_nre) = ATTR_EXPLAINED_BOTH;
                    elseif t_owns
                        attribution(i_r,i_nre) = ATTR_EXPLAINED_T;
                    else
                        attribution(i_r,i_nre) = ATTR_EXPLAINED_L;
                    end
                end

                sigma_t(i_r,i_nre) = out.sigma_t;
                sigma_s(i_r,i_nre) = out.sigma_s;
                passes(i_r,i_nre)  = out.passes;
                auditGrid{i_r,i_nre} = out.audit;

            else
                disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
                if r > r_cap
                    disp(['SKIPPING CASE!     (r = ',num2str(r), ') > (d*(n-d) = ',num2str(r_cap),')'])
                else
                    disp(['SKIPPING CASE!     (r = ',num2str(r), ') > (N = ',num2str(N),')'])
                end
                disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
            end
            i_r = i_r + 1;
        end
    else
        disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
        disp(['SKIPPING n = ',num2str(n_re),': no r in the grid is at most min(d*(n-d), N) = ',num2str(min(r_cap, N))])
        disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
    end
    i_nre = i_nre + 1;
end

end
