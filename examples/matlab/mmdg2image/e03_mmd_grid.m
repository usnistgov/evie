function e03_mmd_grid()
%E03_MMD_GRID  mmdG2Image step 3 -- the two-sample test, over a grid.
%
%   MMD asks whether two sets of shapes are draws from the same distribution.
%   It embeds each sample in a reproducing-kernel Hilbert space, takes the
%   distance between the two mean embeddings, and calibrates it by PERMUTATION:
%   reshuffle the labels many times, recompute, and see where the observed
%   statistic falls in that null.
%
%   shapemmd sweeps a GRID rather than answering once, because the answer can
%   depend on the analysis choices -- the retained rank r and the landmark
%   count n_re. A test run at a single (r, n_re) cannot tell you whether its
%   verdict is robust or an artefact of the two numbers you happened to pick.
%
%   ⚠ CONVENTION, and it is easy to invert by accident:
%       rslt = 1  ->  FAIL TO REJECT the null (the ensembles look alike)
%       rslt = 0  ->  REJECT (they differ)
%
%   ⚠ PARITY: shapemmd returns ELEVEN outputs here and NINE in Python, which
%   drops P0 and L_r.
%
%   Twin of examples/python/mmdg2image/03_mmd_grid.py.

    S = shared_setup();
    [X1, X2, names] = temporal_ensembles(S);
    params = mmd_params();

    r_vals   = [4 8 16];
    nre_vals = [100 200];
    channels = {'Grassmannian (undulation)', 'SPD (scaling)'};

    fprintf('\n%s\nmmdg2image/e03  MMD over an (r, n_re) grid\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('  %s: %d    %s: %d\n', names{1}, numel(X1), names{2}, numel(X2));
    fprintf('  grid: r = %s, n_re = %s\n', mat2str(r_vals), mat2str(nre_vals));
    fprintf('  alpha = %g, %d permutations, median-heuristic bandwidth\n\n', ...
            params.alpha, params.shuff);

    [MMD, rslt] = shapemmd(r_vals, nre_vals, X1, X2, params, S.stype);

    for c = 1:numel(channels)
        fprintf('\n%s\n', channels{c});
        fprintf('  %6s', '');
        for j = 1:numel(nre_vals), fprintf('%18s', sprintf('n_re=%d', nre_vals(j))); end
        fprintf('\n');
        for i = 1:numel(r_vals)
            fprintf('  r=%-4d', r_vals(i));
            for j = 1:numel(nre_vals)
                if isnan(MMD(i,j,c))
                    fprintf('%18s', 'infeasible');
                else
                    if rslt(i,j,c) == 1, v = 'FTR'; else, v = 'reject'; end
                    fprintf('%11.4f %6s', MMD(i,j,c), v);
                end
            end
            fprintf('\n');
        end
    end

    finite = ~isnan(rslt);
    n_rej = sum(rslt(finite) == 0);
    fprintf('\n%d of %d feasible cells reject the null.\n', n_rej, sum(finite(:)));
    if n_rej == sum(finite(:))
        fprintf(['  Unanimous across every (r, n_re) tried, which is what a\n' ...
                 '  robust finding looks like.\n']);
    elseif n_rej == 0
        fprintf(['  No cell rejects. Note this is NOT evidence the ensembles\n' ...
                 '  are the same; failing to reject is not accepting.\n']);
    else
        fprintf(['  The grid DISAGREES with itself, and that is the useful\n' ...
                 '  outcome: report the landscape (e05), not one cell.\n']);
    end

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    for c = 1:numel(channels)
        subplot(1, 2, c);
        imagesc(MMD(:,:,c)); colorbar; hold on;
        set(gca, 'XTick', 1:numel(nre_vals), 'XTickLabel', ...
                 arrayfun(@num2str, nre_vals, 'UniformOutput', false));
        set(gca, 'YTick', 1:numel(r_vals), 'YTickLabel', ...
                 arrayfun(@num2str, r_vals, 'UniformOutput', false));
        xlabel('n_re'); ylabel('r'); title(channels{c});
        for i = 1:numel(r_vals)
            for j = 1:numel(nre_vals)
                if ~isnan(rslt(i,j,c))
                    if rslt(i,j,c) == 1, m = 'o'; else, m = 'x'; end
                    plot(j, i, m, 'Color', 'w', 'MarkerSize', 10, 'LineWidth', 2);
                end
            end
        end
    end
    print(f, fullfile(S.out_dir, 'matlab_mmd_03_grid.png'), '-dpng');
    close(f);

    fprintf('\n--> One cell is an opinion; a grid is a finding.\n\n');
end
