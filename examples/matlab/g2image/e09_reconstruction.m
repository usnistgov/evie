function e09_reconstruction()
%E09_RECONSTRUCTION  G2Image step 9 -- rebuild the shapes, measure what was lost.
%
%   Keeping r modes is a COMPRESSION CLAIM: that r numbers per shape carry the
%   structure. sst_approx cashes that claim by rebuilding physical curves from
%   the normal coordinates, and sst_rmse measures the residual.
%
%   This is the step that keeps the analysis honest. A distance computed at
%   r = 20 is meaningless if r = 20 cannot reproduce the shapes it describes,
%   and the only way to know is to reconstruct and look -- at the aggregate
%   error AND at the WORST shape, because a good mean hides a badly-modeled
%   minority.
%
%   Twin of examples/python/g2image/09_reconstruction.py.

    S = shared_setup('pga');
    SST = S.SST;
    SST.gr_coords = S.gr_coords;
    SST.spd_coords = S.spd_coords;

    fprintf('\n%s\ng2image/e09  Reconstruction and error analysis\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    SST = sst_approx(SST, S.X0, S.U_r);
    R = sst_rmse(SST, S.X0, S.U_r, S.gr_coords);

    N = size(SST.Xapprx, 3);
    r = size(S.gr_coords, 1);
    fprintf('reconstructed %d shapes at r = %d\n\n', N, r);
    fprintf('RMSE over the ensemble:\n');
    fprintf('  mean   %10.4f\n', mean(R.err));
    fprintf('  median %10.4f\n', median(R.err));
    [mx, imx] = max(R.err);
    fprintf('  max    %10.4f   (shape %d)\n', mx, imx);
    fprintf('  min    %10.4f\n', min(R.err));

    fprintf('\n  The mean is not the number that matters. The worst shape is\n');
    fprintf('  %.1fx the mean, and %d shapes exceed twice it. Those are the\n', ...
            mx / max(mean(R.err), 1e-12), sum(R.err > 2*mean(R.err)));
    fprintf('  ones to look at.\n');

    % ---- error vs retained dimension ---------------------------------------
    per_dim = mean(R.err_dim, 2);
    fprintf('\nmean RMSE as dimensions are added:\n');
    for k = unique([1, 2, max(1,floor(r/4)), max(1,floor(r/2)), r])
        if k >= 1 && k <= numel(per_dim)
            fprintf('  r = %3d   %10.4f\n', k, per_dim(k));
        end
    end
    fprintf(['  Diminishing returns are the point: this curve is how you\n' ...
             '  choose r, rather than picking a number and hoping.\n']);

    % ⚠ MATLAB-only: R.Lipschitz is computed via chebfun and is empty under
    % Octave. Report which branch actually ran rather than implying either.
    if isfield(R, 'has_cheb') && R.has_cheb
        fprintf('\nchebfun present: Lipschitz constants were computed.\n');
    else
        fprintf(['\nchebfun NOT present, so the Lipschitz branch of sst_rmse did\n' ...
                 'not run. That branch is invisible to every automated check on\n' ...
                 'an Octave-only machine -- see examples/VERIFYING.md section 5.\n']);
    end

    % ---- figure ------------------------------------------------------------
    f = example_figure();
    subplot(1,3,1);
    hist(R.err, 40);
    xlabel('RMSE'); ylabel('shapes'); title('Reconstruction error');

    subplot(1,3,2);
    loglog(1:numel(per_dim), per_dim, 'o-'); grid on;
    xlabel('dimensions retained'); ylabel('mean RMSE');
    title('Error falls as r grows');

    subplot(1,3,3); hold on;
    plot(R.Xphys(:,1), R.Xphys(:,2), 'Color', [.27 .27 .27], 'LineWidth', 1.6);
    plot(R.Xhat(:,1),  R.Xhat(:,2),  '--', 'Color', [0.90 0.40 0.40], ...
         'LineWidth', 1.4);
    step = max(1, round(size(R.Xphys,1)/40));
    idx = 1:step:size(R.Xphys,1);
    quiver(R.Xphys(idx,1), R.Xphys(idx,2), R.Diff(idx,1), R.Diff(idx,2), 0);
    axis equal;
    title(sprintf('Worst shape (%d)', R.i_err));
    print(f, fullfile(S.out_dir, 'matlab_g2image_09_reconstruction.png'), '-dpng');
    close(f);

    fprintf('\n--> Reconstruction is what makes a choice of r defensible\n');
    fprintf('    rather than arbitrary.\n\n');
end
