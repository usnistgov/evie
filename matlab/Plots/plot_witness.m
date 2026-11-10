function [] = plot_witness(SST1, SST2, wit1, wit2, test_type, cmap, lbl, varargin)
%PLOT_WITNESS  Four-panel shape overlays split by witness sign and ensemble.
%
%   PLOT_WITNESS(SST1, SST2, WIT1, WIT2, TEST_TYPE, CMAP, LBL) builds, for
%   each requested test type, a 2x2 grid of filled SST overlays:
%
%       (1,1) ensemble 1 with w > 0   (1,2) ensemble 2 with w > 0
%       (2,1) ensemble 1 with w < 0   (2,2) ensemble 2 with w < 0
%
%   Witness values are normalized globally to [-1, 1].  A single vertical
%   colorbar uses a diverging blue-white-red colormap centered at zero.
%
%   A second figure shows overlaid histograms of the raw witness values
%   (Octave: hist+bar; MATLAB: histfit+gamma), matching mmd_plot_suite.
%
%   Name-value options:
%     'FontSize'   - Axis label font size (default 14).
%     'LineWidth'  - Outline width fallback when fill unavailable (default 1.5).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%     'Cell'       - [r, n_re], the test cell the witness came from
%                    (WITNESS_CELL names the one SHAPEMMD returns).  Named in
%                    the titles; without it they say "last feasible grid
%                    point".  The SPD witness uses every SPD coordinate and
%                    does not depend on r, so its titles leave r out.
%     'Scale'      - Segmentation scale of the boundaries, named after the
%                    cell (default: not named).
%
%   See also:
%     plot_sst, mmd_plot_suite, pMMD, shapemmd, witness_cell
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('FontSize', 14, 'LineWidth', 1.5, 'IsOctave', [], ...
              'Cell', [], 'Scale', []);
k = 1;
while k <= numel(varargin)
    if ischar(varargin{k}) && isfield(opts, varargin{k})
        opts.(varargin{k}) = varargin{k+1};
        k = k + 2;
    else
        k = k + 1;
    end
end
if isempty(opts.IsOctave)
    opts.IsOctave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
end
is_octave = opts.IsOctave;

%% ---- Diverging colormap (internal — ignores caller cmap) ----------------
div_cmap = build_diverging_cmap(256);
n_cmap = size(div_cmap, 1);

%% ---- Test columns -------------------------------------------------------
switch lower(test_type)
    case 'gr',   cols = 1;     col_labels = {'Grassmannian'};
    case 'spd',  cols = 1;     col_labels = {'SPD'};
    case 'both', cols = [1 2]; col_labels = {'Grassmannian', 'SPD'};
    otherwise,   cols = 1;     col_labels = {test_type};
end

%% ---- Shared axis limits -------------------------------------------------
% Compute extrema per ensemble so unequal N1/N2 don't break vertcat. Within
% one SST struct, Xapprx and Xre share dim 3, so within-struct stacking is
% safe; we then aggregate four scalar mins/maxes across both ensembles.
xs1 = [SST1.Xapprx(:,1,:); SST1.Xre(:,1,:)];
xs2 = [SST2.Xapprx(:,1,:); SST2.Xre(:,1,:)];
ys1 = [SST1.Xapprx(:,2,:); SST1.Xre(:,2,:)];
ys2 = [SST2.Xapprx(:,2,:); SST2.Xre(:,2,:)];
min_x = min([min(xs1(:)), min(xs2(:))]);
max_x = max([max(xs1(:)), max(xs2(:))]);
min_y = min([min(ys1(:)), min(ys2(:))]);
max_y = max([max(ys1(:)), max(ys2(:))]);
pad_x = 0.02 * (max_x - min_x + eps);
pad_y = 0.02 * (max_y - min_y + eps);
xl = [min_x - pad_x, max_x + pad_x];
yl = [min_y - pad_y, max_y + pad_y];

%% ---- Layout constants ---------------------------------------------------
% 2x2 subplot positions leaving right margin for shared colorbar.
L = 0.05; R = 0.88; B = 0.05; T = 0.92;
gx = 0.015; gy = 0.04;
pw = (R - L - gx) / 2;
ph = (T - B - gy) / 2;
sp = { [L,          B+ph+gy, pw, ph], [L+pw+gx,  B+ph+gy, pw, ph]; ...
       [L,          B,       pw, ph], [L+pw+gx,  B,       pw, ph] };

N1 = size(SST1.Xapprx, 3);
N2 = size(SST2.Xapprx, 3);
n_bins = 20;
pct = 0.1;   % bin fraction (matches mmd_plot_suite)

%% ---- Render per test column ---------------------------------------------
for ci = 1:length(cols)
    col = cols(ci);
    if col > size(wit1, 2) || col > size(wit2, 2), continue; end

    w1 = wit1(:, col);
    w2 = wit2(:, col);

    % Global normalization to [-1, 1]
    w_scale = max([max(abs(w1)); max(abs(w2)); eps]);
    w1n = w1 / w_scale;
    w2n = w2 / w_scale;

    %% ---- Figure 1: 4-panel shape overlays -------------------------------
    figure; colormap(div_cmap);

    panels = { SST1, w1n, w1n >= 0,  lbl{1}, 'w > 0'; ...
               SST2, w2n, w2n >= 0,  lbl{2}, '';      ...
               SST1, w1n, w1n <  0,  '',     'w < 0'; ...
               SST2, w2n, w2n <  0,  '',     ''      };
    rc = [1 1; 1 2; 2 1; 2 2];

    for p = 1:4
        ax = axes('Position', sp{rc(p,1), rc(p,2)});
        render_panel(panels{p,1}, panels{p,2}, panels{p,3}, ...
                     div_cmap, n_cmap, opts, is_octave);
        if ~isempty(panels{p,4}), title(panels{p,4}, 'FontSize', opts.FontSize); end
        if ~isempty(panels{p,5}), ylabel(panels{p,5}, 'FontSize', opts.FontSize); end
        axis(ax, 'equal');
        set(ax, 'XLim', xl, 'YLim', yl, 'XTick', [], 'YTick', [], 'Box', 'off');
        try set(ax, 'XColor', 'none', 'YColor', 'none'); catch; end
        try caxis(ax, [-1 1]); catch; end
    end

    % Shared vertical colorbar
    cb_ax = axes('Position', [0.91 0.15 0.025 0.7], 'Visible', 'off');
    try caxis(cb_ax, [-1 1]); catch; end
    try cb = colorbar(cb_ax, 'Position', [0.91 0.15 0.025 0.7]);
    catch; cb = colorbar('Position', [0.91 0.15 0.025 0.7]); end
    try if ~is_octave; cb.Label.String = 'Normalized witness value'; end; catch; end
    try set(cb, 'FontSize', opts.FontSize); catch; end

    % Super-title: the test cell the witness came from
    where = cell_text(col_labels{ci}, opts.Cell, opts.Scale);
    if isempty(where), where = 'last feasible grid point'; end
    sup = sprintf('%s witness --- %s', col_labels{ci}, where);
    if is_octave || exist('sgtitle', 'file') == 0
        t_ax = axes('Position', [0 0 1 1], 'Visible', 'off');
        text(0.5, 0.975, sup, 'HorizontalAlignment', 'center', ...
             'FontSize', opts.FontSize + 2, 'Parent', t_ax);
    else
        sgtitle(sup, 'FontSize', opts.FontSize + 2);
    end

    %% ---- Figure 2: Witness distribution histograms ----------------------
    %  Uses hist+bar (Octave) / histfit (MATLAB), matching mmd_plot_suite.
    figure;
    if is_octave
        [n1, x1] = hist(w1, max(ceil(pct*N1), n_bins));
        h1 = bar(x1, n1, 'FaceColor', [0.27 0.51 0.71], 'EdgeColor', 'k');
        try set(h1, 'FaceAlpha', 0.5); catch; end
        hold on;
        [n2, x2] = hist(w2, max(ceil(pct*N2), n_bins));
        h2 = bar(x2, n2, 'FaceColor', [0.80 0.36 0.36], 'EdgeColor', 'k');
        try set(h2, 'FaceAlpha', 0.5); catch; end
    else
        histfit(w1, max(ceil(pct*N1), n_bins), 'normal'); alpha(0.5);
        hold on;
        histfit(w2, max(ceil(pct*N2), n_bins), 'normal'); alpha(0.5);
    end
    yl_h = ylim;
    plot([0 0], yl_h, 'k--', 'LineWidth', 1);
    hold off;
    xlabel('Witness function value', 'FontSize', opts.FontSize);
    ylabel('Count', 'FontSize', opts.FontSize);
    where = cell_text(col_labels{ci}, opts.Cell, opts.Scale);
    if ~isempty(where), where = [' --- ', where]; end
    title([col_labels{ci}, ' Witness Distribution', where], ...
          'FontSize', opts.FontSize + 2);
    legend(lbl{1}, lbl{2}, 'Location', 'best');
    set(gca, 'FontSize', opts.FontSize); grid on;
end

end


% =========================================================================
%  Helper: the test cell a witness column came from, e.g.
%  'r 75, n_{re} 1000, scale 2' ('' without a cell).  The SPD witness does not
%  depend on r, so its text leaves r out.  Twin of the Python
%  evie.plots.plot_witness.witness_cell_text.
% =========================================================================
function s = cell_text(col_label, rn, scale)
    s = '';
    if isempty(rn), return; end
    parts = {};
    if ~strcmp(col_label, 'SPD')
        parts{end+1} = sprintf('r %d', rn(1));
    end
    parts{end+1} = sprintf('n_{re} %d', rn(2));
    if ~isempty(scale)
        parts{end+1} = sprintf('scale %g', scale);
    end
    s = strjoin(parts, ', ');
end


% =========================================================================
%  Helper: render one panel of witness-colored shapes
% =========================================================================
function [] = render_panel(SST, w_norm, mask, cmap, n_cmap, opts, is_octave)
    indices = find(mask);
    if isempty(indices), return; end

    [~, ord] = sort(prod(SST.evals(indices, :), 2), 'descend');
    indices = indices(ord);

    closed = ~isfield(SST, 'clsd_cond') || SST.clsd_cond;

    hold on;
    for k = 1:length(indices)
        i = indices(k);
        xr = [SST.Xre(:,1,i);    SST.Xre(1,1,i)];
        yr = [SST.Xre(:,2,i);    SST.Xre(1,2,i)];
        xa = [SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)];
        ya = [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)];

        plot(xr, yr, 'Color', [0.75 0.75 0.75], 'LineWidth', 0.5);

        cind = max(1, min(n_cmap, round((w_norm(i)+1)/2*(n_cmap-1)) + 1));
        col = cmap(cind, :);

        filled = false;
        if closed
            try
                if is_octave
                    fill(xa, ya, col, 'EdgeColor', 'none');
                else
                    fill(xa, ya, col, 'FaceAlpha', 0.85, 'EdgeColor', 'none');
                end
                filled = true;
            catch; end
        end
        if ~filled
            plot(xa, ya, 'Color', col, 'LineWidth', opts.LineWidth);
        end
    end
    hold off;
end


% =========================================================================
%  Helper: build diverging blue-white-red colormap
% =========================================================================
function div_cmap = build_diverging_cmap(n)
    if nargin < 1, n = 256; end
    if exist('crameri', 'file')
        try div_cmap = crameri('vik', n);
            if ~isempty(div_cmap) && size(div_cmap, 2) == 3, return; end
        catch; end
    end
    half = floor(n / 2);
    blue  = [ 33  102  172] / 255;
    white = [0.97 0.97 0.97];
    red   = [178   24   43] / 255;
    bw = [linspace(blue(1), white(1), half)', ...
          linspace(blue(2), white(2), half)', ...
          linspace(blue(3), white(3), half)'];
    wr = [linspace(white(1), red(1), n-half)', ...
          linspace(white(2), red(2), n-half)', ...
          linspace(white(3), red(3), n-half)'];
    div_cmap = [bw; wr];
end
