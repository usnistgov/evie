%{
G2Image.m – Image-based shape analysis pipeline
---------------------------------------------------------------------------
Purpose:
  * Imports all images from a directory (with optional subfolders),
    auto-detects format, segments shapes via import_and_segment / grey_seg.
  * Applies Square-Root Quadrature Decomposition (SRQD) to the extracted shapes.
  * Performs Grassmannian and SPD Principal Geodesic Analyses (PGA).
  * Computes product manifold distances, clustering, and reconstruction errors.
  * Visualizes all results in a consolidated block at the end of the script.
Key Parameters:
  - r      : Reduced basis dimension (default 40).
  - n_re   : Number of re-parameterized landmarks (default 500).
  - CUT    : Flag to down-sample Grassmannian coordinates beyond cut locus.
  - stype  : Spline type for re-parameterization (periodic).
Dependencies:
  * All paths, external libraries, and Octave compat are configured by setup().
  * Key functions: import_and_segment, SRQD, Gr_intrinsicmean, Gr_PGA,
    SPD_intrinsicmean, SPD_PGA, sst_approx, plot_sst, etc.
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%}
clearvars; clc; close all;
[DATA_PATH, is_octave] = setup();

% select perceptually uniform colormap (Crameri) when available, else gray
if exist('crameri', 'file')
    cmap = crameri('lapaz'); cmap = cmap(end-20:-1:1,:);
else
    cmap = gray(256);
end

% =========================================================================
%  PARAMETERS
% =========================================================================

%% Dimensionality & hyper-parameters
r = 150;             % dimension of reduced basis <= 2(n_re - 2)
n_re = 1000;         % number of consistent reparameterized landmarks
CUT = false;        % remove shapes beyond Grassmannian convexity radius pi/4 (=inj.rad/2; see Gr_PGA header)
stype = 'periodic'; % spline type for reparameterization

% reference shape: a fixed template with no rotational and no mirror
% symmetry, as the Python recipe (evie/cli/g2_image.py) uses.  SRQD's own
% default is the FIRST curve, which makes the chart depend on curve order.
% Never use a circle: shifting its landmarks only rotates it, so every seam
% ties, and it is its own mirror image, so every traversal ties as well.
ref_shp = chiral_reference(n_re);

%% Segmentation parameters
img_params.type    = 'morph';   % segmentation method (see grey_seg)
img_params.scale   = 2;        % Gaussian smoothing scale for boundary extraction
img_params.min_arc = 5;        % minimum arc-length filter
img_params.tol_int = 1e-8;     % self-intersection tolerance
img_params.keep_border = false; % keep frame-touching shapes (closed frame-hugging) + tag them

% =========================================================================
%  COMPUTATION
% =========================================================================

%% 1. Import and segment all images in directory
% ---- Uncomment as desired ----
% img_dir = fullfile(DATA_PATH, 'battery_images','new'); img_params.sub_reg = [1 151; 1000 850]; % battery crop [x1 y1; x2 y2], = Python BATTERY_SUB_REG
img_dir = fullfile(DATA_PATH, 'sun'); % this image takes no crop

[bnd, labels, img_info] = import_and_segment(img_dir, img_params);
N = numel(bnd);
disp(['Extracted ', num2str(N), ' shapes from ', ...
      num2str(numel(unique(labels))), ' ensemble(s)'])

%% 2. Square-Root Quadrature Decomposition (SRQD)
%  Converts variable-length boundary curves into a standardized
%  representation with n_re landmarks, separating shape (Xstnd),
%  anisotropic scaling (P), and translation (b).
SST = SRQD(bnd, n_re, stype, ref_shp);

% Border tags (keep_border): per-shape touches_border / frame_frac aligned
% with bnd order, threaded into the SST so they survive cut-locus pruning
% (sst_subset downselects them automatically) and can be analyzed downstream.
if isfield(img_params,'keep_border') && img_params.keep_border
    [tb, ff] = border_tags(img_info, img_params);
    if numel(tb) == size(SST.Xstnd, 3)
        SST.touches_border = tb;
        SST.frame_frac     = ff;
        if sum(tb) > 0
            fprintf(['Border shapes: %d of %d touch the image frame ', ...
                     '(max frame fraction %.0f%% -- synthetic edge geometry).\n'], ...
                    sum(tb), numel(tb), 100*max(ff));
        else
            fprintf('Border shapes: none of %d touch the image frame.\n', numel(tb));
        end
    else
        warning('G2Image:borderTagMismatch', ...
                'Border-tag count (%d) ~= shape count (%d); skipping tags.', ...
                numel(tb), size(SST.Xstnd, 3));
    end
end

% guard against r exceeding sample count
if r > N
    disp(['WARNING: r exceeds sample count, reducing to ', num2str(floor(0.9*N))]);
    r = floor(0.9*N);
end

%% 3. Grassmannian PGA
%  Computes the intrinsic (Karcher) mean on Gr(2,n) and projects each
%  standardized shape into tangent-space normal coordinates via PGA.
%  When CUT is true, iteratively removes shapes beyond the convexity
%  radius pi/4 (= half the injectivity radius; may be loosened to the
%  injectivity radius pi/2 with justification -- see Gr_PGA header) and
%  recomputes the mean and PGA until all shapes are within that radius.
disp('Running Gr(n,2) Principal Geodesic Analysis...')
X0 = Gr_intrinsicmean(SST.Xstnd);
tic; [U_r, Sigma, T, SST, X0] = Gr_PGA(X0, SST, r, 'cut', CUT);
r = size(T, 1);
disp(['Finished in ', num2str(toc), ' sec.'])

SST.gr_coords = T(1:r,:);
N = size(SST.Xstnd, 3);

%% 4. SPD PGA
%  Computes the intrinsic mean on the SPD(2) manifold of scaling matrices
%  and extracts 3 principal geodesic coordinates (2x2 SPD has 3 DoF).
disp('Running SPD Principal Geodesic Analysis...')
P0 = SPD_intrinsicmean(SST.P);
tic; [L_r, ~, S] = SPD_PGA(P0, SST.P, 3);
disp(['Finished in ', num2str(toc), ' sec.'])

SST.spd_coords = S;

%% 5. Reduced-rank shape approximation
%  Reconstructs each shape from its r-dimensional Grassmannian coordinates
%  and SPD scaling to measure how well the low-rank basis captures shape.
disp(['Computing SST r = ', num2str(r), ' dim. approximations...']);
tic; SST = sst_approx(SST, X0, U_r);
disp(['Finished in ', num2str(toc), ' sec.'])

%% 6. Product manifold distances
%  Grassmannian distance: norm of tangent-space coordinates (shape variation).
%  SPD distance: norm of normal coordinates (anisotropic scaling variation).
%  Product distance: combined Gr x SPD metric, each component normalized.
%
%  Both are radii in the RETAINED PGA model, not full manifold distances, and
%  that is deliberate: selecting r is the claim that the retained modes carry
%  the structure, so the radius should follow that selection rather than the
%  full ambient tangent.  The SPD factor runs at the full d(d+1)/2 (no nuisance
%  modes to drop), so there the two coincide.  Where the FULL manifold distance
%  is needed -- notably the cut-locus test, whose pi/4 threshold belongs to
%  Gr(p,n) and must not depend on r -- use the DIST output of Gr_PGA.
dGr   = sqrt(sum(T(1:r,:).^2, 1))';
dSPD  = sqrt(sum(S.^2, 1))';
dProd = sqrt(sum([dGr/max(dGr), dSPD/max(dSPD)].^2, 2));

SST.dGr = dGr; SST.dSPD = dSPD; SST.dProd = dProd;

%% 7. Agglomerative clustering on the product manifold
data2cluster = [SST.dGr, SST.dSPD];
if is_octave
    Z = linkage(data2cluster, 'average');
    L = cluster(Z, 'maxclust', 2);
else
    L = clusterdata(data2cluster, 'MaxClust', 2);
end

% build per-cluster SST subsets for visualization
SST_clusters = cell(1, max(L));
for i = 1:max(L)
    SST_clusters{i} = sst_subset(SST, L == i);
end

%% 8. Reconstruction errors & worst-case analysis
%  Computes per-shape RMSE, per-dimension convergence, worst-case
%  pointwise error, multi-resolution reconstructions at r/4, r/2, r,
%  and Lipschitz constants (when chebfun is available).
SST_RMSE = sst_rmse(SST, X0, U_r, T);

% =========================================================================
%  VISUALIZATION
% =========================================================================

%% Fig 1: Extracted boundaries overlaid on source images
%  Each source image is displayed with its segmented boundaries overlaid
%  in white.  At most 6 images are shown.
plot_segimg(img_info, img_params, 'Colormap', cmap);

%% Fig 2: SRQD eigenvalue spectrum
%  Log-log scatter of per-shape eigenvalue pairs from the SRQD.  Points
%  near the y=x line indicate isotropic shapes; deviations reveal
%  anisotropy.  Spread indicates shape diversity in the ensemble.
figure;
loglog(SST.evals(:,1), SST.evals(:,2), 'o'); grid on; hold on;
loglog([min(SST.evals(:,1)); max(SST.evals(:,1))], ...
       [min(SST.evals(:,1)); max(SST.evals(:,1))], 'k', 'LineWidth', 2)
xlabel('\lambda_1'); ylabel('\lambda_2');
title('SRQD eigenvalue pairs (\lambda_1 vs \lambda_2)');

%% Fig 3: Product distance distribution
%  Kernel-smoothed histogram of the combined Gr x SPD distance from the
%  intrinsic mean.  Peaks indicate typical shapes; long tails indicate
%  outliers that differ strongly in undulation or anisotropy.
figure;
if is_octave
    hist(dProd, 100);
    xlabel('d_{Gr x S^2_{++}}(([\~X_0],P_0), \cdot)');
else
    h = histfit(dProd, 100, 'kernel'); alpha(0.5); h(2).Color = 'k';
    xlabel('$$d_{\mathcal{G}_r \times S^2_{++}}(([\widetilde{X}_0],P_0), \cdot)$$', ...
           'Interpreter', 'latex');
end
title('Product manifold distance distribution');

%% Fig 4: Grassmannian vs SPD distance scatter
%  Each point is one shape, colored by its product distance.  The x-axis
%  measures how much the shape undulates relative to the mean (Gr distance)
%  and the y-axis measures how anisotropic its scaling is (SPD distance).
%  Clusters suggest distinct shape families.
figure;
scatter(dGr/max(dGr), dSPD/max(dSPD), 50, dProd, 'filled');
colormap(cmap);
colorbar; grid on; axis equal;
if is_octave
    xlabel('d_{Gr}([X_0],{[X]})');
    ylabel('d_{S^2_{++}}(P_0,{P})');
else
    xlabel('$ d_{\mathcal{G}_r}([X_0],\lbrace [X] \rbrace) $', 'Interpreter', 'latex');
    ylabel('$ d_{S^2_{++}}(P_0,\lbrace P \rbrace ) $', 'Interpreter', 'latex');
end
title('Shape vs. scaling distance');

%% Fig 5–6: PGA coordinate pairwise scatter matrices
%  Plotmatrix of the first 10 Grassmannian normal coordinates (Fig 5) and
%  all 3 SPD coordinates (Fig 6).  Off-diagonal panels reveal correlations
%  between modes; diagonal panels show marginal distributions.
figure; plotmatrix(T(1:min([10,r]),:)', '.'); title('Grassmannian normal coordinates');
figure; plotmatrix(S(1:3,:)', '.'); title('SPD normal coordinates');

%% Fig 7: Shape distance overlay
%  Each extracted boundary drawn at its physical location, colored by its
%  Grassmannian distance from the intrinsic mean.  Warmer colors indicate
%  shapes that deviate more from the population average.
figure;
plot_sst(SST, 'Gr');
set(gca, 'YDir', 'reverse');
colormap(cmap);
colorbar off; colorbar('southoutside');
if ~is_octave
    title('$d_{\mathcal{G}_r\times \mathcal{P}}(([\widetilde{X}_0],P_0), \cdot)$', ...
          'Interpreter', 'latex');
else
    title('d_{Gr x P}(([\~X_0],P_0), \cdot)');
end

%% Fig 8+: Per-cluster shape overlays
%  One figure per agglomerative cluster.  Boundaries are colored by
%  product distance within that cluster, with a fixed [0 1] color scale
%  so clusters can be compared visually.
for i = 1:numel(SST_clusters)
    figure;
    plot_sst(SST_clusters{i}, 'prod');
    set(gca, 'YDir', 'reverse');
    colormap(cmap);
    set(gca, 'CLim', [0 1]);
    title(['Cluster ', num2str(i), ' (N = ', num2str(sum(L == i)), ')']);
end

%% Fig: Reconstruction error distribution
%  Kernel-smoothed histogram of per-shape RMSE at the chosen r.  A tight
%  distribution near zero means the r-dim basis faithfully captures the
%  ensemble; heavy tails indicate shapes that need more dimensions.
figure;
if is_octave
    hist(SST_RMSE.err, ceil(0.25*N));
    xlabel(sprintf('||X_r - X*||_{inf,2}, r = %d', r));
else
    h = histfit(SST_RMSE.err, ceil(0.25*N), 'kernel'); alpha(0.5); h(2).Color = 'k';
    xlabel(['$$\Vert X_r - X^* \Vert_{\infty,2}$$, r = ', num2str(r)], ...
           'Interpreter', 'latex');
end
title('Reconstruction RMSE distribution');

%% Fig: RMSE convergence over dimensionality
%  Log-log plot of mean, min, and max RMSE across all shapes as the basis
%  dimension increases from 1 to r.  The slope indicates the effective
%  dimensionality of the shape space — a sharp elbow means a compact basis
%  suffices, while a gradual decline suggests richer shape variation.
figure;
loglog(1:size(U_r,2), mean(SST_RMSE.err_dim,2), 'k', 'LineWidth', 1.5); grid on; hold on;
loglog(1:size(U_r,2), max(SST_RMSE.err_dim,[],2), 'k--');
loglog(1:size(U_r,2), min(SST_RMSE.err_dim,[],2), 'k--');
if is_octave
    xlabel('r'); ylabel('RMSE');
else
    xlabel('r', 'Interpreter', 'latex'); ylabel('RMSE', 'Interpreter', 'latex');
end
legend('Mean', 'Max', 'Min', 'Location', 'northeast');
title('Reconstruction RMSE vs. basis dimension');

%% Fig: Worst-case reconstruction comparison
%  Solid line: original physical shape.  Dashed line: r-dim reconstruction.
%  Red dots mark the landmark with the largest pointwise error, and black
%  quiver arrows show the displacement field between the two curves.
figure;
plot(SST_RMSE.Xphys(:,1), SST_RMSE.Xphys(:,2), '-'); hold on;
plot(SST_RMSE.Xhat(:,1), SST_RMSE.Xhat(:,2), '--'); axis equal;
scatter(SST_RMSE.Xphys(SST_RMSE.i_err,1), SST_RMSE.Xphys(SST_RMSE.i_err,2), 25, 'r');
scatter(SST_RMSE.Xhat(SST_RMSE.i_err,1), SST_RMSE.Xhat(SST_RMSE.i_err,2), 25, 'r');
quiver(SST_RMSE.Xphys(:,1), SST_RMSE.Xphys(:,2), SST_RMSE.Diff(:,1), SST_RMSE.Diff(:,2), ...
       "off", 'k', 'ShowArrowHead', 'off');
if is_octave
    title(sprintf('Worst-case RMSE = %.4f, r = %d', SST_RMSE.err_chk, r));
else
    title(['Worst-case $$\Vert X_r - X^* \Vert_{\infty,2}$$ = ', ...
           num2str(SST_RMSE.err_chk), ', r = ', num2str(r)], 'Interpreter', 'latex');
end
legend('Original', 'Reconstructed', 'Location', 'northeast');

%% Fig: Multi-resolution reconstruction (r/4, r/2, r)
%  Gray circles: original landmarks of the worst-case shape.  Colored
%  curves: reconstructions at increasing basis dimensions (r/4, r/2, r).
%  Demonstrates how fidelity improves as more PGA modes are included.
%  When chebfun is available, legend entries include the Lipschitz constant
%  of the Chebyshev interpolant derivative at each dimension.
C = [0.8660 0.3290      0;
     0.3290 0.7130 1.0000;
     0.0660 0.4430 0.7450];

fig_dim = figure;
plot(SST_RMSE.Xphys(:,1), SST_RMSE.Xphys(:,2), 'o', 'Color', 0.5*ones(1,3), ...
     'LineWidth', 1, 'MarkerSize', 6); hold on;
if ~is_octave, colororder(C); end

for k = 3:-1:1
    if is_octave
        plot(SST_RMSE.Xhat_dims{k}(:,1), SST_RMSE.Xhat_dims{k}(:,2), '-', ...
             'LineWidth', 2, 'Color', C(k,:));
    else
        plot(SST_RMSE.Xhat_dims{k}(:,1), SST_RMSE.Xhat_dims{k}(:,2), '-', 'LineWidth', 2);
    end
end
axis equal;
if ~is_octave
    set(gca(fig_dim), 'Visible', 'off');
end

% build legend with Lipschitz constants when available
if SST_RMSE.has_cheb && ~is_octave
    legend('Original', ...
           ['$r = ', num2str(SST_RMSE.dims(3)), ' \,(\lambda_r \approx ', num2str(SST_RMSE.Lipschitz(3), '%.2f'), ')$'], ...
           ['$r = ', num2str(SST_RMSE.dims(2)), ' \,(\lambda_r \approx ', num2str(SST_RMSE.Lipschitz(2), '%.2f'), ')$'], ...
           ['$r = ', num2str(SST_RMSE.dims(1)), ' \,(\lambda_r \approx ', num2str(SST_RMSE.Lipschitz(1), '%.2f'), ')$'], ...
           'Interpreter', 'latex', 'FontSize', 14, 'Location', 'northeast');
elseif SST_RMSE.has_cheb
    legend('Original', ...
           sprintf('r = %d (L ~ %.2f)', SST_RMSE.dims(3), SST_RMSE.Lipschitz(3)), ...
           sprintf('r = %d (L ~ %.2f)', SST_RMSE.dims(2), SST_RMSE.Lipschitz(2)), ...
           sprintf('r = %d (L ~ %.2f)', SST_RMSE.dims(1), SST_RMSE.Lipschitz(1)), ...
           'Location', 'northeast');
else
    legend('Original', ['r = ', num2str(SST_RMSE.dims(3))], ...
                        ['r = ', num2str(SST_RMSE.dims(2))], ...
                        ['r = ', num2str(SST_RMSE.dims(1))], 'Location', 'northeast');
end
title('Reconstruction at varying basis dimensions');
