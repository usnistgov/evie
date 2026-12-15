function [MMD, rslt, tThresh, SST1, SST2, X0, U_r, P0, L_r, wit1, wit2, pVal] = shapemmd(r_vals, nre_vals, X1, X2, params, stype)
%SHAPEMMD  Product-manifold MMD test over a grid of (r, n_re) values.
%
%   [MMD, RSLT, TTHRESH, SST1, SST2, X0, U_R, P0, L_R, WIT1, WIT2, PVAL] =
%   SHAPEMMD(R_VALS, NRE_VALS, X1, X2, PARAMS, STYPE) learns the
%   Grassmannian and SPD product submanifold from two cell-array
%   ensembles of curves (planar d=2 or space curves d=3), then sweeps
%   over all combinations of
%   reduced dimension r in R_VALS and landmark count n_re in NRE_VALS,
%   invoking pMMD at each point to fill the output arrays.
%
%   Inputs (d = ambient embedding dimension: 2 planar, 3 space curves):
%     r_vals   - Vector of candidate reduced dimensions
%                (1 <= r <= d*(n_re - d); = 2*n_re - 4 for planar d=2).
%     nre_vals - Vector of candidate landmark counts for
%                reparameterization.
%     X1       - Cell array of K-by-d curve matrices (ensemble 1).
%     X2       - Cell array of K-by-d curve matrices (ensemble 2).
%     params   - Struct forwarded to pMMD.  Key fields:
%                  .sig       - Kernel bandwidth (-1 = median heuristic).
%                  .shuff     - Number of bootstrap permutations.
%                  .alpha     - Significance level.
%                  .version   - 'custom' or 'matlab'.
%                  .stnd      - Standardize coordinates (logical).
%                  .test      - Which sub-test to run ('gr', 'spd',
%                               or omit for both).
%                  .i_PGA     - Optional logical vector selecting which
%                               of the pooled samples participate in
%                               PGA learning.
%     stype    - Spline type for csape reparameterization
%                (e.g., 'periodic').
%
%   Outputs:
%     MMD      - (|r_vals| x |nre_vals| x nTests) array of MMD
%                statistics.  NaN where the (r, n_re) pair is infeasible.
%     rslt     - Same size as MMD; 1 = fail to reject H0, 0 = reject.
%     tThresh  - Same size as MMD; p-values or bootstrap thresholds
%                depending on params.version.
%     SST1     - SST struct for ensemble 1 at the last feasible n_re.
%     SST2     - SST struct for ensemble 2 at the last feasible n_re.
%     X0       - Grassmannian Frechet mean (n_re x d).
%     U_r      - Grassmannian PGA basis (n_re*d x r_max).
%     P0       - SPD Frechet mean (d x d).
%     L_r      - SPD PGA basis (d(d+1)/2 x r_max).
%     WIT1     - (N1 x nTests) witness function evaluations for ensemble 1
%                at the last feasible (r, n_re) grid point.  Empty when
%                params.version is 'matlab' or no feasible point exists.
%     WIT2     - (N2 x nTests) witness function evaluations for ensemble 2
%                (same conventions as WIT1).
%     pVal     - Same size as MMD; each test's p-value (pMMD's sixth
%                output), under either version.  NaN where no test ran.
%                The p-value is what decides (reject when pVal <= alpha),
%                and what says how close the call was: pMMD's "too close
%                to call" warning is |pVal - alpha| <= 1/(shuff + 1).
%
%   Notes:
%     - The product submanifold is learned once per n_re value using
%       sst_tPCA; only the coordinate truncation changes across r_vals.
%     - Cases where r > d*(n_re - d) or the combined sample size is too
%       small are filled with NaN and a diagnostic message is printed.
%
%   Example:
%     params.sig = -1; params.shuff = 1000; params.alpha = 0.05;
%     params.version = 'custom';
%     [MMD, rslt, tThr] = shapemmd([4 10 20], [100 500], X1, X2, params, 'periodic');
%
%   See also:
%     pMMD, sst_tPCA
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% sample sizes
N1 = numel(X1); N2 = numel(X2);

% ambient embedding dimension (2 planar, 3 space curves).  The Grassmannian
% PGA component cap is the dimension of the Gr(d, n_re) horizontal tangent
% space: d*n_re - d^2 = d*(n_re - d) (= 2*n_re - 4 for planar d=2).
d = size(X1{1}, 2);

% preallocate
num_tst = 2; % default
% or specify a user test
if isfield(params,'test')
    if strcmpi(params.test,'gr') || strcmpi(params.test,'spd')
        num_tst = 1;
    else
        num_tst = 2;
    end
end
% NaN until computed, as in the Python twin (evie.mmd.shapemmd).  The
% insufficient-sample branch below writes NaN only at (i_r = 1, i_nre), so
% with zeros here the rest of that column came back as MMD = 0, rslt = 0:
% a silent "reject" for tests that never ran.
MMD = NaN(length(r_vals),length(nre_vals),num_tst);
tThresh = MMD; rslt = MMD; pVal = MMD;
wit1 = []; wit2 = [];

i = 1; i_nre = 1;
% Only show a waitbar when someone can watch it.  Under `matlab -batch`,
% -nodisplay or a headless Octave there is nobody to see it, and creating one
% either fails or costs a re-render per update (see critEnsemble).  Progress
% is printed below either way, so results and the log are unchanged.
show_bar = local_gui_available();
if show_bar
    hWaitbar = waitbar(0,sprintf('Calculating r = %d, n = %d',r_vals(1),nre_vals(1)));
end
for n_re = nre_vals
    i_r = 1;
    % Gr(d, n_re) horizontal-space dimension caps the number of PGA modes.
    r_cap = d*(n_re - d);
    N = N1 + N2;
    % One PGA per column, sized for the largest r the column can serve: r may
    % exceed neither d(n_re - d) nor the N shapes.  Cells above either limit
    % are skipped one by one below and the rest are tested; the leading PGA
    % directions do not depend on how many are computed, so a tested cell
    % gets the answer it would get with no larger r in the grid.  (Until
    % 2026-11-18 one r above N skipped the whole column, small r included.)
    % Mirrors evie/mmd/shapemmd.py.
    if any(r_vals <= min(r_cap, N))
        % Learn fixed product submanifold once
        [SST1, SST2, X0, U_r, P0, L_r] = sst_tPCA(min([r_cap, max(r_vals), N]), ...
                                                  n_re, X1, X2, params, stype);
        for r = r_vals
            if show_bar
                waitbar((i-1)/(length(r_vals)*length(nre_vals)), hWaitbar, ...
                        sprintf('Calculating r = %d, n = %d',r,n_re))
            end
                % check the dimension and sample-size limits
                if r <= r_cap && r <= N
                    disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
                    disp(['                         (r = ',num2str(r), ', n = ',num2str(n_re),')'])
                    disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')

                    % run hypothesis test
                    [rslt(i_r,i_nre,:), MMD(i_r,i_nre,:), tThresh(i_r,i_nre,:), wit1, wit2, ...
                     pVal(i_r,i_nre,:)] = ...
                            pMMD(SST1.gr_coords(1:min(r, end), :), SST1.spd_coords, ...
                                 SST2.gr_coords(1:min(r, end), :), SST2.spd_coords, params);

                else
                    disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
                    if r > r_cap
                        disp(['SKIPPING CASE!     (r = ',num2str(r), ') > (d*(n-d) = ',num2str(r_cap),')'])
                    else
                        disp(['SKIPPING CASE!     (r = ',num2str(r), ') > (N = ',num2str(N),')'])
                    end
                    disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
                    MMD(i_r,i_nre,:) = NaN;
                    tThresh(i_r,i_nre,:) = NaN;
                    rslt(i_r,i_nre,:) = NaN;
                    pVal(i_r,i_nre,:) = NaN;
                end

            % increment
            i=i+1; i_r = i_r + 1;
        end
    else
        disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
        disp(['SKIPPING n = ',num2str(n_re),': no r in the grid is at most min(d*(n-d), N) = ',num2str(min(r_cap, N))])
        disp('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
        MMD(i_r,i_nre,:) = NaN;
        tThresh(i_r,i_nre,:) = NaN;
        rslt(i_r,i_nre,:) = NaN;
        pVal(i_r,i_nre,:) = NaN;
    end
    % increment
    i_nre = i_nre+1;
end

if show_bar
    close(hWaitbar);
end

end

% -------------------------------------------------------------------------

function tf = local_gui_available()
%LOCAL_GUI_AVAILABLE  True only when a person could actually see a waitbar.
%   Octave exposes isguirunning(); MATLAB answers with usejava('desktop'),
%   which is false under -batch / -nodisplay / -nojvm.  Anything unexpected
%   counts as headless: skipping a progress bar is always safe, drawing one
%   is not.  Same test as critEnsemble's.
    tf = false;
    try
        if exist('OCTAVE_VERSION', 'builtin') ~= 0
            tf = exist('isguirunning') ~= 0 && isguirunning();
        else
            tf = usejava('desktop');
        end
    catch
        tf = false;
    end
end
