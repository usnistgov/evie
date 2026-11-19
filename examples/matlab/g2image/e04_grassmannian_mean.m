function e04_grassmannian_mean()
%E04_GRASSMANNIAN_MEAN  G2Image step 4 -- the intrinsic (Karcher) mean shape.
%
%   The standardized shapes are points on a Grassmannian, which is curved. You
%   cannot average them by adding coordinates and dividing: the arithmetic mean
%   of points on a sphere is not on the sphere. The Karcher mean minimizes the
%   sum of squared GEODESIC distances, found by iterating
%
%       log-map to the tangent space -> average there -> exp-map back
%
%   It anchors everything after it. Every distance the pipeline reports is
%   measured from this point, so if it has not converged, nothing downstream
%   means anything -- which is why the convergence history is printed rather
%   than hidden. Watching ||V||_F fall by orders of magnitude per iteration is
%   the evidence; the absence of an error message is not.
%
%   Twin of examples/python/g2image/04_grassmannian_mean.py.

    S = shared_setup('srqd');
    Xstnd = S.SST.Xstnd;
    [n_re, d, N] = size(Xstnd);

    fprintf('\n%s\ng2image/e04  Grassmannian intrinsic (Karcher) mean\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('ensemble: %d shapes, each a %dx%d point on Gr(%d, %d)\n\n', ...
            N, n_re, d, d, n_re);

    % Gr_intrinsicmean's second output is the convergence history.
    [X0, Vhist] = Gr_intrinsicmean(Xstnd);
    Vhist = Vhist(:);

    fprintf('\nKarcher iteration -- norm of the mean tangent vector:\n');
    for i = 1:numel(Vhist)
        if i > 1 && Vhist(i) > 0
            fprintf('  iter %2d   ||V||_F = %.6e   (%8.1fx)\n', i, Vhist(i), ...
                    Vhist(i-1)/Vhist(i));
        else
            fprintf('  iter %2d   ||V||_F = %.6e\n', i, Vhist(i));
        end
    end
    fprintf('\nconverged in %d iterations to %.2e\n', numel(Vhist), Vhist(end));
    fprintf(['  Each step shrinks the residual by orders of magnitude. That is\n' ...
             '  what convergence looks like; a flat history means it stalled.\n']);

    fprintf('\nmean shape X0: %dx%d\n', size(X0,1), size(X0,2));

    % The arithmetic mean is NOT the intrinsic mean, and the gap is the point.
    euclid = mean(Xstnd, 3);
    [Q, ~] = qr(euclid, 0);           % nearest point with orthonormal columns
    fprintf('\ndistance from the naive coordinate-wise mean: %.4f\n', ...
            norm(Q - X0, 'fro'));
    fprintf(['  Averaging coordinates does not respect the manifold. On a\n' ...
             '  curved space the honest mean is the one defined by geodesic\n' ...
             '  distance.\n']);

    % ---- figure ------------------------------------------------------------
    f = example_figure();
    subplot(1,2,1); hold on;
    idx = round(linspace(1, N, min(60, N)));
    for i = idx
        plot(Xstnd(:,1,i), Xstnd(:,2,i), 'Color', [.75 .75 .75]);
    end
    plot(X0(:,1), X0(:,2), 'Color', [0.84 0.32 0.51], 'LineWidth', 2.5);
    axis equal; title(sprintf('%d shapes and their Karcher mean', numel(idx)));

    subplot(1,2,2);
    semilogy(1:numel(Vhist), Vhist, 'o-'); grid on;
    xlabel('iteration'); ylabel('||V||_F');
    title('Convergence of the Karcher iteration');
    print(f, fullfile(S.out_dir, 'matlab_g2image_04_karcher.png'), '-dpng');
    close(f);

    fprintf('\n--> Every distance the pipeline reports is measured from this\n');
    fprintf('    point.\n\n');
end
