function figs = plot_scale_sweep(scale_vals, r_vals, nre_vals, MMD, rslt, Nshp, is_octave, cmap, test_label)
%PLOT_SCALE_SWEEP  Scale sweep summary with global ambiguity convention.
%
%   FIGS = PLOT_SCALE_SWEEP(SCALE_VALS, R_VALS, NRE_VALS, MMD, RSLT, NSHP, IS_OCTAVE, CMAP, TEST_LABEL)
%   produces a 3-subplot figure summarizing a smoothing-scale sweep using
%   *global* conditional averages over all (r, n_re) pairs at each scale.
%
%   This matches the Python ``plot_scale_sweep`` convention (see
%   ``python/evie/plots/decision_landscape.py``).  Unlike the per-r
%   ambiguity computed by ``decision_land``—which averages over n_re within
%   each r separately—the global approach pools all (r, n_re) outcomes into
%   a single pr_accept / pr_reject at each scale.  This captures cross-r
%   disagreement (e.g. r=5 accepts while r=100 rejects) that per-r
%   ambiguity can miss.
%
%   Multi-test convention (mirror of Python): the CALLER slices one test
%   response and calls once per test — this function takes a 3-D
%   (Nr x Nn x n_scales) slab, like Python's per-t_idx loop.
%
%   Subplot 1: MMD envelope (accept/reject scatter, mean line, min/max fill)
%   Subplot 2: Global ambiguity (pr_accept, pr_reject, mean ambiguity)
%   Subplot 3: Ensemble sample sizes per scale
%
%   Inputs:
%     scale_vals - Vector of Gaussian smoothing scales.
%     r_vals     - Vector of r-values (dimensionality parameter).
%     nre_vals   - Vector of n_re values (quadrature points).
%     MMD        - 3-D array (Nr x Nn x n_scales): ONE test's MMD statistics.
%     rslt       - Same shape as MMD; decision outcomes (1 = fail to reject).
%     Nshp       - Matrix (n_scales x 2) of per-scale ensemble sizes.
%     is_octave  - Logical flag for Octave compatibility.
%     cmap       - Colormap matrix (unused, reserved for future extension).
%     test_label - Optional response name for the title (e.g. 'Grassmannian',
%                  'SPD'); default 'Grassmannian'.
%
%   Outputs:
%     figs       - Array of figure handles.
%
%   See also:
%     decision_land, plot_decision, plot_study1, plot_study2
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

if nargin < 9 || isempty(test_label)
    test_label = 'Grassmannian';
end

n_scales = length(scale_vals);
Nr = length(r_vals);
Nn = length(nre_vals);

% Ensure logical rslt for indexing
rslt_bool = (rslt == 1);

% ---- Global conditional averages over (r, n_re) at each scale ----------
% Pool all (r, n_re) decisions at each scale into single pr_accept/pr_reject.
pr_accept_global = zeros(n_scales, 1);
pr_reject_global = zeros(n_scales, 1);
mean_ambig       = zeros(n_scales, 1);

for i_s = 1:n_scales
    % Extract this test's (r x n_re) slab at scale i_s
    rslt_2d = rslt(:, :, i_s);
    valid_mask = ~isnan(rslt_2d);
    n_valid = sum(valid_mask(:));
    if n_valid > 0
        pr_accept_global(i_s) = sum(rslt_2d(valid_mask)) / n_valid;
        pr_reject_global(i_s) = sum(1 - rslt_2d(valid_mask)) / n_valid;
        mean_ambig(i_s) = 4 * pr_accept_global(i_s) * pr_reject_global(i_s);
    end
end

% ---- 3-subplot summary figure ------------------------------------------
figs = [];
fig = figure;
figs = [figs, fig];

% -- Subplot 1: MMD envelope with accept/reject scatter --
MMD_mean = zeros(n_scales, 1);
MMD_min  = zeros(n_scales, 1);
MMD_max  = zeros(n_scales, 1);

subplot(3, 1, 1); hold on;
for i_s = 1:n_scales
    tst_MMD = MMD(:, :, i_s);
    MMD_mean(i_s) = mean(tst_MMD(:));
    MMD_min(i_s)  = min(tst_MMD(:));
    MMD_max(i_s)  = max(tst_MMD(:));

    MMD_vec  = reshape(tst_MMD, Nr*Nn, 1);
    rslt_vec = reshape(rslt_bool(:, :, i_s), Nr*Nn, 1);

    if is_octave
        % Octave's scatter rejects combined color+marker specs ('ko');
        % plot with a linespec renders the same accept/reject markers
        plot(scale_vals(i_s) * ones(sum(rslt_vec), 1), ...
             MMD_vec(rslt_vec), 'ko', 'MarkerSize', 12, 'LineWidth', 1);
        plot(scale_vals(i_s) * ones(sum(~rslt_vec), 1), ...
             MMD_vec(~rslt_vec), 'kx', 'MarkerSize', 12, 'LineWidth', 1);
    else
        scatter(scale_vals(i_s) * ones(sum(rslt_vec), 1), ...
                MMD_vec(rslt_vec), 200, 'ko', 'LineWidth', 1);
        scatter(scale_vals(i_s) * ones(sum(~rslt_vec), 1), ...
                MMD_vec(~rslt_vec), 200, 'kx', 'LineWidth', 1);
        alpha(0.5);
    end
end

% Envelope fill
if is_octave
    fill([scale_vals(:); scale_vals(end:-1:1)'], ...
         [MMD_min; MMD_max(end:-1:1)], ...
         0.75*ones(1,3), 'EdgeColor', 'none');
else
    fill([scale_vals(:); scale_vals(end:-1:1)'], ...
         [MMD_min; MMD_max(end:-1:1)], ...
         0.5*ones(1,3), 'FaceAlpha', 0.25, 'EdgeColor', 'none');
end
plot(scale_vals, MMD_mean, '.-', 'LineWidth', 3, 'MarkerSize', 20);
grid on;
set(gca, 'FontSize', 24, 'XTickLabel', {});
title([test_label, ' MMD scale sweep (global ambiguity)']);
if is_octave
    ylabel('MMD(H, rho_t, rho_t_hat)');
else
    ylabel('$$MMD(\mathcal{H},\rho_t,\hat{\rho}_t)$$', 'Interpreter', 'latex');
end

% -- Subplot 2: Global ambiguity --
subplot(3, 1, 2); hold on;
plot(scale_vals, pr_accept_global, 'ko-', 'LineWidth', 2, 'MarkerSize', 15);
plot(scale_vals, pr_reject_global, 'kx-', 'LineWidth', 2, 'MarkerSize', 15);
plot(scale_vals, mean_ambig, '.-', 'LineWidth', 2, 'MarkerSize', 25);
set(gca, 'FontSize', 24, 'XTickLabel', {}, ...
    'YLim', [-0.05 1.1]);
grid on;
if is_octave
    ylabel('Global Ambiguity');
    legend('P(accept)', 'P(reject)', 'Ambiguity');
else
    ylabel('Global Ambiguity', 'Interpreter', 'latex');
    legend('P(accept)', 'P(reject)', 'Ambiguity', 'Interpreter', 'latex');
end

% -- Subplot 3: Ensemble sizes --
subplot(3, 1, 3);
plot(scale_vals, Nshp, '.-', 'LineWidth', 2, 'MarkerSize', 20);
set(gca, 'FontSize', 24);
grid on;
if is_octave
    xlabel('sigma (smoothing length scale)', 'FontSize', 24);
    ylabel('Ensemble Size', 'FontSize', 24);
else
    xlabel('$\sigma$ (smoothing length scale)', 'Interpreter', 'latex', 'FontSize', 24);
    ylabel('Ensemble Size', 'Interpreter', 'latex', 'FontSize', 24);
end

end
