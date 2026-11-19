function e06_grassmannian_pga()
%E06_GRASSMANNIAN_PGA  G2Image step 6 -- intrinsic mean, PGA, and the cut locus.
%
%   The standardized shapes are points on a Grassmannian, which is curved. The
%   arithmetic mean of points on a sphere is not on the sphere, so the anchor
%   for everything downstream is the KARCHER mean: the point minimizing the sum
%   of squared geodesic distances.
%
%   PGA is then PCA in the tangent space at that mean. Each shape gets r normal
%   coordinates instead of n_re x 2 landmarks.
%
%   ⚠ TWO NUMBERS THAT ARE NOT THE SAME THING.
%
%     ||T||     the RANK-r MODEL RADIUS. T = U_r'*Delta (the field gr_coords)
%               keeps only the retained
%               directions, so it under-reports. That is BY DESIGN: choosing r
%               IS the claim that those modes carry the structure.
%     ||Delta|| the FULL-RANK geodesic distance, returned as Gr_PGA's trailing
%               DIST output. The cut-locus test must use THIS. A validity test
%               that depended on r would be circular -- pruning changes the
%               population, hence the mean, hence the basis, hence T itself.
%
%   Twin of examples/python/g2image/06_grassmannian_pga.py.

    S = shared_setup('pga');
    CUT_RADIUS = pi / 4;      % convexity radius of the Grassmannian

    fprintf('\n%s\ng2image/e06  Grassmannian PGA and the cut locus\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    N = size(S.SST.Xstnd, 3);
    fprintf('%d shapes -> PGA with r = %d\n\n', N, S.r_eff);
    fprintf('  U_r    %-14s orthonormal tangent basis\n', mat2str(size(S.U_r)));
    fprintf('  Sigma  %-14s singular values\n', mat2str(size(S.Sigma)));
    fprintf('  T = gr_coords  %-14s normal coordinates per shape\n', ...
            mat2str(size(S.gr_coords)));

    % ⚠ PARITY: MATLAB's Gr_PGA returns Sigma as the singular value MATRIX
    % straight from svd(); Python's PGAResult.Sigma is already a vector. Treat
    % Sigma(:) as the singular values here and you get 172^2 of them.
    if size(S.Sigma, 1) > 1 && size(S.Sigma, 2) > 1
        sig = diag(S.Sigma);
    else
        sig = S.Sigma(:);
    end
    sig = sig(1:min(S.r_eff, numel(sig)));
    frac = cumsum(sig.^2) / sum(sig.^2);
    k90 = find(frac >= 0.90, 1);
    fprintf('\n%d of %d retained modes carry 90%% of their variance\n', ...
            k90, numel(sig));

    % ---- the projected norm is NOT the distance ----------------------------
    % Ask Gr_PGA for the trailing DIST output: exact geodesic distances from
    % the mean, computed at full rank.
    [~, ~, ~, ~, ~, DIST] = Gr_PGA(S.X0, S.SST, S.r_eff, 'cut', false);
    proj = sqrt(sum(S.gr_coords.^2, 1))';
    full = DIST(:);

    fprintf('\n||T|| (model radius) vs ||Delta|| (true geodesic distance):\n');
    fprintf('  %-22s %8s %10s %10s\n', 'quantity', 'min', 'median', 'max');
    fprintf('  %-22s %8.4f %10.4f %10.4f\n', sprintf('||T||  rank-%d', ...
            S.r_eff), min(proj), median(proj), max(proj));
    fprintf('  %-22s %8.4f %10.4f %10.4f\n', '||Delta||  full rank', ...
            min(full), median(full), max(full));
    fprintf('\n  ||T|| <= ||Delta|| always: %d\n', all(proj <= full + 1e-9));
    fprintf('  worst under-report: %.4f\n', max(full - proj));

    fprintf('\nshapes past the pi/4 convexity radius (%.4f):\n', CUT_RADIUS);
    fprintf('  by the true distance    : %d\n', sum(full > CUT_RADIUS));
    fprintf('  by ||T|| at r = %-8d: %d\n', S.r_eff, sum(proj > CUT_RADIUS));

    % At a generous r the two counts often agree, and saying otherwise would be
    % claiming a difference that is not on screen. The gap is a LOW-RANK
    % phenomenon: the fewer modes retained, the more ||T|| under-reports, and
    % the more shapes the projected norm fails to flag.
    fprintf('\n  They may agree at this r. The gap opens as r falls:\n');
    fprintf('  %8s %14s %16s\n', 'r', 'flagged by ||T||', 'true count');
    for rr = unique([2, 4, 8, S.r_eff])
        if rr >= S.r_eff && rr ~= S.r_eff, continue; end
        [~, ~, Tr] = Gr_PGA(S.X0, S.SST.Xstnd, rr);
        pr = sqrt(sum(Tr.^2, 1))';
        fprintf('  %8d %14d %16d\n', rr, sum(pr > CUT_RADIUS), ...
                sum(full > CUT_RADIUS));
    end
    fprintf('\n  The true count never moves -- it does not depend on r. The\n');
    fprintf('  ||T|| count does, which is exactly why a validity test built on\n');
    fprintf('  it would be circular.\n');

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    subplot(1,3,1);
    semilogy(1:numel(sig), sig, 'o-'); grid on;
    xlabel('mode'); ylabel('singular value'); title('PGA spectrum');
    subplot(1,3,2);
    plot(frac, 'o-'); hold on; plot([1 numel(frac)], [0.9 0.9], 'k--'); grid on;
    xlabel('modes retained'); ylabel('cumulative variance');
    title(sprintf('90%% at %d modes', k90));
    subplot(1,3,3);
    plot(full, proj, '.'); hold on;
    lim = [0 max([full; proj])*1.05];
    plot(lim, lim, 'k--');
    plot([CUT_RADIUS CUT_RADIUS], lim, 'r-');
    xlabel('||Delta|| full rank'); ylabel(sprintf('||T|| rank-%d', S.r_eff));
    title('gap = the modes PGA discarded');
    print(f, fullfile(S.out_dir, 'matlab_g2image_06_pga.png'), '-dpng');
    close(f);

    fprintf('\n--> ||T|| answers "how far in the model I chose"; ||Delta||\n');
    fprintf('    answers "is the model valid here".\n\n');
end
