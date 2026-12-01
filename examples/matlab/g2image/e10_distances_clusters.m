function e10_distances_clusters()
%E10_DISTANCES_CLUSTERS  G2Image step 10 -- product distances and grouping.
%
%   Each shape now has two radii from the mean:
%
%       dGr  = ||gr_coords||   how unusual its UNDULATION is
%       dSPD = ||spd_coords||  how unusual its SCALING is
%
%   dProd combines them AFTER normalizing each to its own maximum. That
%   normalization is what makes them comparable at all: they are distances on
%   different manifolds in different units, and adding them raw would let
%   whichever has the larger numeric range decide every ranking on its own.
%
%   Keeping the two axes separate is the point. A scatter of dGr against dSPD
%   says WHICH KIND of unusual a shape is, which a single combined number
%   cannot.
%
%   ⚠ Octave has no clusterdata; this uses linkage + cluster, which setup()
%   makes available. The Python twin drives evie.engine.clustering, a registry
%   where every method carries a `caveat` string -- that registry has no MATLAB
%   equivalent, so the caveat is stated here in prose instead.
%
%   Twin of examples/python/g2image/10_distances_clusters.py.

    S = shared_setup('pga');
    SST = S.SST;
    SST.gr_coords = S.gr_coords;
    SST.spd_coords = S.spd_coords;

    fprintf('\n%s\ng2image/e10  Product distances and clustering\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    dGr  = sqrt(sum(S.gr_coords.^2, 1))';
    dSPD = sqrt(sum(S.spd_coords.^2, 1))';
    dProd = sqrt((dGr/max(max(dGr),1e-12)).^2 + (dSPD/max(max(dSPD),1e-12)).^2);
    SST.dGr = dGr; SST.dSPD = dSPD; SST.dProd = dProd;
    N = numel(dProd);

    fprintf('%d shapes\n\n', N);
    fprintf('  %-8s %10s %11s %11s\n', '', 'min', 'median', 'max');
    fprintf('  %-8s %10.4f %11.4f %11.4f\n', 'dGr',  min(dGr),  median(dGr),  max(dGr));
    fprintf('  %-8s %10.4f %11.4f %11.4f\n', 'dSPD', min(dSPD), median(dSPD), max(dSPD));
    fprintf('  %-8s %10.4f %11.4f %11.4f\n', 'dProd',min(dProd),median(dProd),max(dProd));

    span = (max(dSPD)-min(dSPD)) / max(max(dGr)-min(dGr), 1e-12);
    fprintf('\ndSPD''s range is %.0fx dGr''s. That is why dProd normalizes each\n', span);
    fprintf('  factor by its own maximum first; added raw, dSPD would decide\n');
    fprintf('  every ranking by itself.\n');

    c = corr(dGr, dSPD);
    fprintf('\ncorrelation between dGr and dSPD: %+.3f\n', c);
    if abs(c) < 0.3
        fprintf('  Weak, so the two factors are close to independent here.\n');
    else
        fprintf('  Moderate. They are related but far from redundant: r^2 is\n');
        fprintf('  %.2f, so about %.0f%% of the variation in one is NOT explained\n', ...
                c^2, (1-c^2)*100);
        fprintf('  by the other. Collapsing them would throw that away, and with\n');
        fprintf('  it the ability to say WHICH factor drove a result.\n');
    end

    % ---- clustering ---------------------------------------------------------
    k = 3;
    feats = [dGr, dSPD];
    Z = linkage(feats, 'average');
    L = cluster(Z, 'maxclust', k);
    fprintf('\nagglomerative (average linkage) into k = %d:\n', k);
    for c_i = 1:k
        fprintf('  cluster %d: %d shapes\n', c_i, sum(L == c_i));
    end
    fprintf(['\n  NOTE: average linkage uses pairwise separation, which the\n' ...
             '  flattening distorts away from the mean. Read the result as\n' ...
             '  local structure relative to the mean, not as a global\n' ...
             '  statement about the manifold. And k is IMPOSED, not\n' ...
             '  discovered -- a different method gives different groups on the\n' ...
             '  same data.\n']);

    % ---- figures ------------------------------------------------------------
    SST = sst_approx(SST, S.X0, S.U_r);

    % ⚠ NOT scatter(). Under Octave's gnuplot toolkit -- the one that can print
    % headlessly -- a scatter object fails outright with
    %   __gnuplot_draw_axes__: unknown object class, scatter
    % so the color-by-value is done by binning dProd and drawing each bin with
    % plot(), which every toolkit renders.
    f = example_figure(); hold on;
    nbin = 5;
    edges = linspace(min(dProd), max(dProd) + eps, nbin + 1);
    cols = [0.22 0.53 0.90; 0.10 0.62 0.44; 0.79 0.52 0.00;
            0.90 0.40 0.40; 0.84 0.32 0.51];
    for b = 1:nbin
        m = dProd >= edges(b) & dProd < edges(b+1);
        if any(m)
            plot(dGr(m), dSPD(m), 'o', 'Color', cols(b,:), ...
                 'MarkerFaceColor', cols(b,:), 'MarkerSize', 4);
        end
    end
    xlabel('dGr  (undulation)'); ylabel('dSPD  (scaling)');
    title('Which KIND of unusual?  (color = dProd, binned)');
    print(f, fullfile(S.out_dir, 'matlab_g2image_10_distance_scatter.png'), '-dpng');
    close(f);

    f = example_figure();
    for c_i = 1:k
        subplot(1, k, c_i);
        sub = sst_subset(SST, find(L == c_i));
        plot_sst(sub, 'prod');
        title(sprintf('cluster %d  (%d shapes)', c_i, sum(L == c_i)));
    end
    print(f, fullfile(S.out_dir, 'matlab_g2image_10_clusters.png'), '-dpng');
    close(f);

    fprintf('\n--> dProd ranks; the (dGr, dSPD) plane explains. Report both.\n\n');
end
