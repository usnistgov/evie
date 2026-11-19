%{
mmdG2Image.m – MMD hypothesis test on image-derived shapes
-----------------------------------------------------------------------------------------
Purpose:
  * Imports and segments image ensembles from a directory tree using
    import_and_segment, then runs the product-manifold MMD two-sample
    hypothesis test (shapemmd) across an optional grid of Gaussian
    smoothing scales.
  * Subfolders in the image directory define separate ensembles for the
    two-sample test (e.g. 'new' vs 'old').
  * Optionally sweeps (r, n_re) grids (enable numerical-experiment mode below).
  * Visualizes MMD statistics, decision landscapes, and ambiguity metrics.
Dependencies:
  * All paths, external libraries, and Octave compat are configured by setup().
  * Core functions: import_and_segment, shapemmd, decision_land.
  * shapemmd shows a waitbar only when a desktop or GUI is running
    (usejava('desktop') / isguirunning()); headless runs print progress.
  * mmd_plot_suite and plot_decision are MATLAB-only (histfit, repcell,
    gplotmatrix, OOP axes access).  Simplified inline alternatives are
    provided for the Octave path.
Note:
  One-off mode (default): r_vals = 50, nre_vals = 500, scales = 5.
  Numerical-experiment mode: uncomment the r_vals / nre_vals / scales vectors
  below to enable the decision-landscape and smoothing-study visualizations.
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
%}
clearvars; clc; close all;

%% Setup
% Bootstrap: add matlab/ to path so setup.m is found from any CWD.
addpath(fullfile(fileparts(mfilename('fullpath')), '..'));     % matlab/ (parent of EBC/)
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

%% MMD test parameters
params.sig        = -1;                 % kernel bandwidth (-1 = median heuristic)
params.shuff      = 1000;               % bootstrap permutations
params.bootForce  = 1;                  % custom-only heuristic
params.alpha      = 0.01;               % significance level
params.version    = 'custom';           % MMD test version: 'custom' or 'matlab'
params.stnd       = false;              % standardize normal coordinates?
params.test       = 'both';               % test type: 'gr', 'spd', or 'both'
params.cut        = false;              % drop shapes past pi/4 from the pooled ensembles (see sst_tPCA)

% Octave does not have the default 'fastsquaredeuclidean'
if is_octave
    params.nml_dist = 'squaredeuclidean';
end

%% Segmentation parameters
img_params.type    = 'morph';   % segmentation method (see grey_seg)
% min_arc = 5 is the default in both languages: small, so nothing is discarded
% before you have seen it.  On 2048^2 solar frames that keeps many short
% contours alongside the coronal-hole and active-region boundaries; raise it
% (e.g. 200, as examples/matlab/temporal_params.m does) to compare only the
% larger structures.
img_params.min_arc = 5;         % minimum arc-length filter
img_params.tol_int = 1e-8;      % self-intersection tolerance
% No sub_reg: the full frame.  [1 151; 1000 850] is the battery-image crop
% and is meaningless on a solar frame -- restore it with that dataset.
img_params.sub_reg = [];        % optional sub-region crop [x1 y1; x2 y2]
img_params.keep_border = false; % keep frame-touching shapes (frame-hugging) + tag them
stype              = 'periodic'; % spline type for reparameterization
% Closed curves are registered against chiral_reference at every n_re, as
% G2Image registers them; the archetype is closed, so open curves keep SRQD's
% first-curve default.
if strcmp(stype, 'periodic')
    params.ref_shape = @chiral_reference;
end

%% Ensemble selection (two-sample test compares exactly two groups)
% Leave empty to use the two groups that exist.  Set them to choose explicitly
% when the directory offers more than two, e.g. groups = {'new', 'old'};
% Note 'root' is the label given to loose images sitting in the dataset root
% alongside subfolders -- it is not a designed ensemble.
groups = {};

%% Smoothing scale(s)
scales = 2;                          % one-off: single scale
% scales = 0:1:20; plt_flg = false;  % sweep smoothing scale space

%% Grid dimensions – one-off vs numerical experiment
r_vals   = 50;   plt_flg = true;  % one-off: single (r, n_re)
nre_vals = 500;
% ---- Uncomment for numerical experiment ----
% r_vals   = 5:5:100;  plt_flg = false;
% nre_vals = [100 500 1000];

%% Data path
% data/sun_temporal is the default two-sample set: MMD needs TWO groups, and
% this holds one EUV channel at two observation times, one subdirectory each.
% Same instrument, same channel, different day -- the contrast is physical and
% its answer genuinely open, which is the honest shape of the question this
% pipeline exists to ask.  It is what examples/ and notebook 06 use.
%
% MPEG7 (apples vs bats) contrasts by shape CLASS instead, so the answer is
% knowable -- useful as a fast check that the machinery runs.  It is fetched
% rather than shipped (./scripts/fetch_mpeg7.sh): no license accompanies
% CE-Shape-1, so we do not redistribute it.  It needs two settings changed,
% and each one matters:
%     img_params.type = 'mask'; img_params.keep_border = true;
% 'morph' is a top-hat, a TEXTURE operator; these silhouettes are bilevel and
% have no texture, so it shatters each into fragments (174 curves from 40
% images, median arc 75 px) rather than tracing the one outline each image
% contains.  'mask' gives 40 from 40.  Without keep_border the 9
% frame-touching bats vanish, leaving 20 apples against 11 bats.
%
% data/sun itself leads the single-dataset demos (G2Image.m) and holds one
% image, so it cannot drive a two-sample test.
%
% Battery imagery was the previous default and ships again as of 2026-09-13
% (cleared by NLR; credit them -- see data/battery_images/README.md).  It wants
% img_params.sub_reg = [1 151; 1000 850] -- the same pixels as Python's
% BATTERY_SUB_REG ((150, 850), (0, 1000)); uncomment the line below to use it.
img_dir = fullfile(DATA_PATH, 'sun_temporal');
% img_dir = fullfile(DATA_PATH, 'MPEG7');
% img_dir = fullfile(DATA_PATH, 'battery_images');

% =========================================================================
%  PRE-ALLOCATE
% =========================================================================

% infer number of inference tests
if strcmpi(params.test, 'gr') || strcmpi(params.test, 'spd')
    numel_tst = 1;
else
    numel_tst = 2;
end

smth_i  = 1;
MMD     = zeros(length(r_vals), length(nre_vals), numel_tst, length(scales));
tThresh = MMD;  rslt = MMD;
% decision-landscape aggregates carry a TEST dimension (multi-test
% convention mirroring Python, owner decision 2026-07-15): one landscape
% per response — ambig/pr_accept/pr_reject are (r x test x scale).
ambig     = zeros(length(r_vals), numel_tst, length(scales));
pr_accept = zeros(length(r_vals), numel_tst, length(scales));
pr_reject = zeros(length(r_vals), numel_tst, length(scales));
Nshp    = zeros(length(scales), 2);
% response labels for per-test figures (mirror of Python RESPONSE_LABELS)
if strcmpi(params.test, 'gr')
    tst_lbls = {'Grassmannian'};
elseif strcmpi(params.test, 'spd')
    tst_lbls = {'SPD'};
else
    tst_lbls = {'Grassmannian', 'SPD'};
end

% =========================================================================
%  Main loop over smoothing scales
% =========================================================================
% Scale sweep: masks are SCALE-INDEPENDENT — grey_seg applies .scale only at
% the final mask->boundary extraction (maskLevelSet) — so segment ONCE and
% replay the extraction tail per scale via boundaries_from_masks.
% Bit-identical to re-segmenting at every scale, without redoing I/O,
% thresholding, or morphology n_scales times.  (Python twin:
% build_sweep_cache / sweep_ensembles(cache=...).)
sweep_mode = length(scales) > 1;
if sweep_mode
    img_params.scale = scales(1);
    [~, ~, img_info, seg_masks] = import_and_segment(img_dir, img_params);
end

for scl = scales

    %% 1. Import and segment all images (subfolders define ensembles)
    img_params.scale = scl;
    if sweep_mode
        [bnd, labels] = boundaries_from_masks(seg_masks, img_params, scl);
    else
        [bnd, labels, img_info] = import_and_segment(img_dir, img_params);
    end

    % Split boundaries into two ensembles by subfolder label.
    % Mirrors evie.engine.runner._select_groups: an explicit choice wins, two
    % groups are used only when exactly two exist, and anything ambiguous is an
    % error rather than a silent pick.  The previous grp{1}/grp{2} discarded any
    % further groups without a word and -- because loose top-level images are
    % labeled 'root' when subfolders exist -- turned a single-subfolder
    % directory into a two-sample test of subfolder-vs-root.
    grp = unique(labels, 'stable');
    if numel(grp) < 2
        error('mmdG2Image:twoGroups', ...
              'Need at least 2 subfolders for two-sample test, found %d.', numel(grp));
    end
    if exist('groups', 'var') && ~isempty(groups)
        if numel(groups) ~= 2
            error('mmdG2Image:twoGroups', ...
                  'groups must name exactly 2 ensembles, got %d.', numel(groups));
        end
        if strcmp(groups{1}, groups{2})
            error('mmdG2Image:twoGroups', 'groups must name two DIFFERENT ensembles.');
        end
        for gi = 1:2
            if ~any(strcmp(grp, groups{gi}))
                error('mmdG2Image:unknownGroup', ...
                      'Unknown ensemble ''%s''. Available: %s.', ...
                      groups{gi}, strjoin(grp(:)', ', '));
            end
        end
        sel = groups;
    elseif numel(grp) > 2
        error('mmdG2Image:ambiguousGroups', ...
              ['%d groups found (%s), but a two-sample test compares exactly ' ...
               'two. Set groups = {''A'',''B''} to choose explicitly.'], ...
              numel(grp), strjoin(grp(:)', ', '));
    elseif any(strcmp(grp, 'root'))
        other = grp(~strcmp(grp, 'root'));
        error('mmdG2Image:rootGroup', ...
              ['Found one subfolder (''%s'') plus loose images in the dataset ' ...
               'root. That comparison is rarely intended and will not be ' ...
               'assumed -- set groups explicitly, or move the loose images ' ...
               'into their own subfolder.'], other{1});
    else
        sel = {grp{1}, grp{2}};
    end
    idx1 = strcmp(labels, sel{1});
    idx2 = strcmp(labels, sel{2});
    X1   = bnd(idx1);  lbl{1} = sel{1};
    X2   = bnd(idx2);  lbl{2} = sel{2};

    % Per-ensemble border surfacing (keep_border): is boundary clipping
    % distributed unevenly across the two ensembles (a possible MMD confounder)?
    % Skipped in sweep mode: img_info holds the cache-build extraction, so
    % its border tags would not align with this scale's boundaries.
    if ~sweep_mode && isfield(img_params,'keep_border') && img_params.keep_border
        [tb, ff] = border_tags(img_info, img_params);
        if numel(tb) == numel(labels)
            % sel, not grp: report on the ensembles actually being compared
            for gi = 1:2
                gm = strcmp(labels, sel{gi});
                nb = sum(tb(gm));
                if nb > 0
                    fprintf('Border shapes [%s]: %d of %d touch the frame (max %.0f%%).\n', ...
                            sel{gi}, nb, sum(gm), 100*max(ff(gm)));
                else
                    fprintf('Border shapes [%s]: none of %d touch the frame.\n', ...
                            sel{gi}, sum(gm));
                end
            end
        end
    end

    %% Visualize image and extracted boundaries
    if plt_flg
        plot_segimg(img_info, img_params, 'Colormap', cmap);
    end

    %% 2. Run MMD hypothesis test
    [MMD(:,:,:,smth_i), rslt(:,:,:,smth_i), tThresh(:,:,:,smth_i), ...
        SST1, SST2, X0, U_r, ~, ~, wit1, wit2] = shapemmd(r_vals, nre_vals, X1, X2, params, stype);
    Nshp(smth_i,:) = [numel(X1), numel(X2)];

    %% Visualize MMD results
    if plt_flg
        mmd_plot_suite(SST1, SST2, X0, U_r, cmap, lbl);

        % Witness function visualization
        if ~isempty(wit1)
            SST1_a = sst_approx(SST1, X0, U_r);
            SST2_a = sst_approx(SST2, X0, U_r);
            % name the grid cell shapemmd's witness belongs to
            [r_w, nre_w] = witness_cell(r_vals, nre_vals, rslt(:,:,:,smth_i));
            plot_witness(SST1_a, SST2_a, wit1, wit2, params.test, cmap, lbl, ...
                         'Cell', [r_w, nre_w], 'Scale', img_params.scale);
        end
    end

    %% Decision landscape  (requires grid >= 2x2)
    % Multi-test convention (mirror of Python / plot_decision): one
    % landscape per response.  For the SPD test r is a Grassmannian
    % truncation, so its decisions vary only along n — a flat r-axis in
    % the SPD landscape is expected and honest.
    if size(MMD,1)*size(MMD,2) >= 4
        [ambig(:,:,smth_i), pr_reject(:,:,smth_i), pr_accept(:,:,smth_i)] = ...
            decision_land(r_vals, nre_vals, MMD(:,:,:,smth_i), rslt(:,:,:,smth_i));
        if is_octave
            % --- Octave: simplified ambiguity stem plot, per test -----
            for tst = 1:numel_tst
                figure(); hold on;
                plot(r_vals, pr_accept(:,tst,smth_i), 'ko-', 'LineWidth', 2, 'MarkerSize', 10);
                plot(r_vals, pr_reject(:,tst,smth_i), 'kx-', 'LineWidth', 2, 'MarkerSize', 10);
                stem(r_vals, ambig(:,tst,smth_i));
                set(gca, 'XScale', 'log', 'FontSize', 24, ...
                            'XLim', [min(r_vals) max(r_vals)]); grid on;
                xlabel('r (dimensionality)'); ylabel('Ambiguity');
                title([tst_lbls{tst}, ' decision landscape']);
                legend('pr_accept', 'pr_reject', 'Ambiguity');
            end
        else
            figure(1); hold on;
            % plot_decision loops the responses itself (one figure per test)
            plot_decision(r_vals, nre_vals, MMD(:,:,:,smth_i), ...
                            rslt(:,:,:,smth_i), [], params, cmap);
        end
    end

    % iterate
    smth_i = smth_i + 1;
end

% (G2Image_Study.mat save removed 2026-07-16 — unused clutter, owner call.
%  EVIE sessions are the durable output; re-add a save() here if a study
%  needs the raw grids.)

% =========================================================================
%  Smoothing-study visualizations  (active only when length(scales) > 1)
% =========================================================================
n_lvl = 1; Nr = length(r_vals); Nn = length(nre_vals);

if length(scales) > 1

    rslt = (rslt == 1);

    % One figure set per test (multi-test convention, mirror of Python's
    % per-t_idx loop in _run_scale_sweep).
    for tst = 1:numel_tst

    % --- 2-D contour overview -------------------------------------------
    % contourf named-property syntax differs between engines; MATLAB only.
    if ~is_octave
        figure;
        plot_study2(r_vals, scales, squeeze(MMD(:,n_lvl,tst,:)), ...
                    squeeze(rslt(:,n_lvl,tst,:)), [], params);
        colormap(cmap); set(gca, 'XScale', 'linear', 'FontSize', 24);
        ylabel('$$\sigma$$ (Gaussian scale)', 'Interpreter', 'latex', 'FontSize', 24);
        title([tst_lbls{tst}, ' contour overview']);
    else
        % Octave: simple imagesc overview
        figure;
        imagesc(r_vals, scales, squeeze(MMD(:,n_lvl,tst,:))');
        colorbar; colormap(cmap);
        set(gca, 'FontSize', 24);
        xlabel('r (dimensionality)'); ylabel('sigma (Gaussian scale)');
        title([tst_lbls{tst}, ' contour overview']);
    end

    % --- 3-subplot summary: MMD envelope | ambiguity | sample sizes -----
    MMD_mean = zeros(length(scales),1); figure; hold on;
    MMD_min  = MMD_mean; MMD_max = MMD_mean;

    for i = 1:length(scales)
        % 'all' flag unavailable in Octave – use (:) linearization
        tst_MMD = MMD(:,:,tst,i);
        MMD_mean(i) = mean(tst_MMD(:));
        MMD_min(i)  = min(tst_MMD(:));
        MMD_max(i)  = max(tst_MMD(:));

        MMD_vec  = reshape(squeeze(MMD(:,:,tst,i)),  Nn*Nr, 1);
        rslt_vec = reshape(squeeze(rslt(:,:,tst,i)), Nr*Nn, 1);

        if is_octave
            % Octave's scatter rejects combined color+marker specs ('ko');
            % plot with a linespec renders the same accept/reject markers
            subplot(3,1,1), plot(scales(i)*ones(sum(rslt_vec),1),  MMD_vec(rslt_vec),  'ko', 'MarkerSize', 12, 'LineWidth', 1); hold on;
            subplot(3,1,1), plot(scales(i)*ones(sum(~rslt_vec),1), MMD_vec(~rslt_vec), 'kx', 'MarkerSize', 12, 'LineWidth', 1);
        else
            subplot(3,1,1), scatter(scales(i)*ones(sum(rslt_vec),1),  MMD_vec(rslt_vec),  200, 'ko', 'LineWidth', 1); hold on;
            subplot(3,1,1), scatter(scales(i)*ones(sum(~rslt_vec),1), MMD_vec(~rslt_vec), 200, 'kx', 'LineWidth', 1);
            alpha(0.5);  % transparency not supported in Octave
        end
    end

    if is_octave
        fill([scales'; scales(end:-1:1)'], [MMD_min; MMD_max(end:-1:1)], ...
              0.75*ones(1,3), 'EdgeColor', 'none');  % no FaceAlpha in Octave
    else
        fill([scales'; scales(end:-1:1)'], [MMD_min; MMD_max(end:-1:1)], ...
              0.5*ones(1,3), 'FaceAlpha', 0.25, 'EdgeColor', 'none');
    end
    subplot(3,1,1), plot(scales, MMD_mean, '.-', 'LineWidth', 3, 'MarkerSize', 20); grid on;
    set(gca, 'FontSize', 24, 'XTickLabel', {});
    title([tst_lbls{tst}, ' MMD scale sweep']);
    if is_octave
        ylabel('MMD(H, rho_t, rho_t_hat)');
    else
        ylabel('$$MMD(\mathcal{H},\rho_t,\hat{\rho}_t)$$', 'Interpreter', 'latex');
    end

    % --- mean ambiguity ------------------------------------------------
    % (per-r convention; curves show the first r-value's probabilities
    % across scales, as before — now per test)
    subplot(3,1,2),
    plot(scales, squeeze(pr_accept(1,tst,:)), 'ko-', 'LineWidth', 2, 'MarkerSize', 15); hold on;
    plot(scales, squeeze(pr_reject(1,tst,:)), 'kx-', 'LineWidth', 2, 'MarkerSize', 15);
    max_ambig  = squeeze(max(ambig(:,tst,:),[],1))';
    mean_ambig = squeeze(mean(ambig(:,tst,:),1));
    if is_octave
        fill([0, scales], [0, max_ambig], 0.75*ones(1,3), 'EdgeColor', 'none');
    else
        fill([0, scales], [0, max_ambig], 0.5*ones(1,3), 'FaceAlpha', 0.25, 'EdgeColor', 'none');
    end
    if is_octave
        plot(scales, mean_ambig, '.-', 'LineWidth', 2, 'MarkerSize', 25);
        ylabel('Mean Ambiguity');
    else
        plot(scales, mean_ambig, '.-', 'linewidth', 2, 'markersize', 25);
        ylabel('Mean Ambiguity', 'Interpreter', 'latex');
    end
    set(gca, 'XLim', [0 30], 'Ylim', [0 1], 'FontSize', 24, 'XTickLabel', {}); grid on;

    % --- sample sizes ----------------------------------------------------
    subplot(3,1,3), plot(scales, Nshp, '.-', 'linewidth', 2, 'markersize', 20)
    set(gca, 'XLim', [0 30], 'FontSize', 24); grid on;
    if is_octave
        xlabel('sigma (smoothing length scale)', 'FontSize', 24);
        ylabel('Ensemble Size', 'FontSize', 24);
    else
        xlabel('$\sigma$ (smoothing length scale)', 'Interpreter', 'latex', 'FontSize', 24);
        ylabel('Ensemble Size', 'Interpreter', 'latex', 'FontSize', 24);
    end

    % --- Global ambiguity convention (matches Python plot_scale_sweep) ----
    % Pools all (r, n_re) decisions at each scale into a single pr_accept /
    % pr_reject, then ambig = 4*pr_accept*pr_reject.  This captures cross-r
    % disagreement that the per-r convention above can miss.  Per-test
    % slices, like Python's caller loop.
    plot_scale_sweep(scales, r_vals, nre_vals, ...
                     reshape(MMD(:,:,tst,:),  Nr, Nn, length(scales)), ...
                     reshape(rslt(:,:,tst,:), Nr, Nn, length(scales)), ...
                     Nshp, is_octave, cmap, tst_lbls{tst});

    end  % per-test figure loop

end
