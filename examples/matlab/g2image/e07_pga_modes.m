function e07_pga_modes()
%E07_PGA_MODES  G2Image step 7 -- what the principal modes look like.
%
%   A PGA mode is a direction in the tangent space at the mean. Walking along
%   it deforms the mean shape, and WATCHING that deformation is the only way to
%   say what a mode means. "Mode 1 carries 31% of the variance" is a number;
%   "mode 1 elongates the shape along one axis" is a finding.
%
%   This surface has a dedicated helper, plot_PGA_modes.m, which nothing in
%   the pipeline calls -- so this example is the only place it is exercised.
%
%   ⚠ PARITY: Python has NO twin of plot_PGA_modes. Its example builds the
%   mode walk by hand, unflattening each column of U_r with order='F' because
%   U_r is column-major to match this surface. Reshape it in C order there and
%   you get a scrambled curve that still plots without error.
%
%   Twin of examples/python/g2image/07_pga_modes.py.

    S = shared_setup('pga');

    fprintf('\n%s\ng2image/e07  Visualising the principal geodesic modes\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    % Sigma is the singular value MATRIX here (Python returns a vector).
    if size(S.Sigma,1) > 1 && size(S.Sigma,2) > 1
        sig = diag(S.Sigma);
    else
        sig = S.Sigma(:);
    end
    sig = sig(1:min(S.r_eff, numel(sig)));
    share = sig.^2 / sum(sig.^2);

    n_modes = min(4, numel(sig));
    fprintf('showing the first %d of %d retained modes\n\n', n_modes, numel(sig));
    for m = 1:n_modes
        fprintf('  mode %d: singular value %.4f, %5.1f%% of their variance\n', ...
                m, sig(m), share(m)*100);
    end
    fprintf('\n  first %d modes together: %.1f%%\n', n_modes, ...
            sum(share(1:n_modes))*100);

    % ---- the shipped helper -------------------------------------------------
    f = example_figure();
    try
        plot_PGA_modes(S.X0, S.U_r, n_modes);
        fprintf('\nplot_PGA_modes drew %d modes.\n', n_modes);
    catch err
        % Its chebfun branch computes curvature colouring and is MATLAB-only;
        % say so rather than let an Octave failure look like a broken example.
        fprintf('\nplot_PGA_modes unavailable here: %s\n', err.message);
        fprintf('  (its curvature colouring uses chebfun, which is MATLAB-only;\n');
        fprintf('   drawing the mode walk directly instead)\n');
        clf;
        n_re = size(S.X0, 1);
        for m = 1:n_modes
            subplot(n_modes, 1, m); hold on;
            H = reshape(S.U_r(:,m), n_re, 2);
            for a = linspace(-1, 1, 5)
                Xa = Gr_exp(a * sig(m), S.X0, H);
                plot(Xa(:,1), Xa(:,2), 'LineWidth', 1.2);
            end
            plot(S.X0(:,1), S.X0(:,2), 'k--', 'LineWidth', 1.0);
            axis equal off;
            title(sprintf('mode %d -- %.1f%% of variance', m, share(m)*100));
        end
    end
    print(f, fullfile(S.out_dir, 'matlab_g2image_07_pga_modes.png'), '-dpng');
    close(f);

    fprintf('\n--> A mode is only interpretable once you watch it deform the\n');
    fprintf('    mean.\n\n');
end
