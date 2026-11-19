function e08_spd_pga()
%E08_SPD_PGA  G2Image step 8 -- the other factor: SPD scaling.
%
%   SRQD split each shape into undulation (Xstnd) and scaling (P). Steps 4-7
%   analyzed the undulation on a Grassmannian. P needs its own treatment,
%   because symmetric positive-definite matrices also form a curved space --
%   averaging them entrywise can even leave the cone -- so it gets its own
%   mean, its own log/exp pair, and its own PGA.
%
%   Three conventions worth seeing:
%
%   * The coordinates are NORMAL coordinates. SPD_PGA whitens each log map by
%     the mean, P0^(-1/2), and vectorizes it with spd_svec (off-diagonals
%     times sqrt 2), so the length of a shape's coordinate vector is its
%     geodesic distance from the mean, dist_SPD(P0, P). That radius is dSPD.
%   * A 2x2 SPD matrix has THREE degrees of freedom, so SPD_PGA is called with
%     r = 3, NOT with the Grassmannian's r.
%   * The SPD factor is deliberately FULL RANK. There is no nuisance direction
%     in a 3-dimensional tangent space to drop, so unlike the Grassmannian side
%     there is no model-order choice to make here.
%
%   Twin of examples/python/g2image/08_spd_pga.py.

    S = shared_setup('srqd');
    P = S.SST.P;
    N = size(P, 3);
    SPD_DIM = 3;                       % d(d+1)/2 for d = 2

    fprintf('\n%s\ng2image/e08  SPD PGA -- the scaling factor\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('%d SPD matrices, each %dx%d\n\n', N, size(P,1), size(P,2));

    P0 = SPD_intrinsicmean(P);
    [~, ~, Sc] = SPD_PGA(P0, P, SPD_DIM);

    fprintf('\nintrinsic mean P0:\n');
    fprintf('    %10.4f %10.4f\n', P0(1,1), P0(1,2));
    fprintf('    %10.4f %10.4f\n', P0(2,1), P0(2,2));
    fprintf('\n  spd_coords  %dx%d   %d coordinates per shape\n', size(Sc,1), ...
            size(Sc,2), SPD_DIM);
    fprintf('  d(d+1)/2 = 3 for d = 2, so r = 3 here regardless of the\n');
    fprintf('  Grassmannian r.\n');

    % ---- log/exp round trip, the SPD analog of e05 ------------------------
    i = round(N/2);
    V = SPD_log(P0, P(:,:,i));
    back = SPD_exp(1, P0, V);          % SPD_exp takes (t, P, S), like Gr_exp
    fprintf('\nlog/exp round trip on shape %d: error %.3e\n', i, ...
            max(max(abs(back - P(:,:,i)))));

    % ---- normal coordinates: the radius is the distance --------------------
    radius = sqrt(sum(Sc.^2, 1))';
    fprintf('\nnormal coordinates: |spd_coords| against dist_SPD(P0, P), max gap %.3e\n', ...
            max(abs(radius - dist_SPD(P0, P))));
    fprintf(['  The length of a shape''s SPD coordinates IS its geodesic distance\n' ...
             '  from the mean. That is what makes them normal coordinates, and it\n' ...
             '  is why dSPD = |spd_coords| is a distance and not just a norm.\n']);

    % ---- why the intrinsic mean, not the entrywise one ---------------------
    naive = mean(P, 3);
    fprintf('\nentrywise mean vs intrinsic mean:\n');
    fprintf('  entrywise  det = %10.4f\n', det(naive));
    fprintf('  intrinsic  det = %10.4f\n', det(P0));
    fprintf('  Frobenius gap  = %10.4f\n', norm(naive - P0, 'fro'));
    fprintf(['  Both are positive-definite here, but they are different\n' ...
             '  matrices, and only the intrinsic one is a mean in the geometry\n' ...
             '  P actually lives in.\n']);

    % ---- figure ------------------------------------------------------------
    f = example_figure();
    subplot(1,3,1);
    plot(Sc(1,:), Sc(2,:), '.'); grid on;
    xlabel('SPD coordinate 1'); ylabel('SPD coordinate 2');
    title('Shapes in SPD normal coordinates');

    subplot(1,3,2);
    ev = S.SST.evals;
    loglog(ev(:,1), ev(:,2), '.'); hold on;
    lim = [min(ev(:))*0.9, max(ev(:))*1.1];
    loglog(lim, lim, 'k--');
    xlabel('eigenvalue 1'); ylabel('eigenvalue 2');
    title('Eigenvalues of P (dashed = isotropic)');

    subplot(1,3,3); hold on;
    th = linspace(0, 2*pi, 100)';
    circle = [cos(th), sin(th)];
    for k = round(linspace(1, N, min(40, N)))
        e = circle * P(:,:,k);
        plot(e(:,1), e(:,2), 'Color', [0.79 0.52 0.00 ]);
    end
    e0 = circle * P0;
    plot(e0(:,1), e0(:,2), 'Color', [0.84 0.32 0.51], 'LineWidth', 2.5);
    axis equal; title('What P does: the unit circle, scaled');
    print(f, fullfile(S.out_dir, 'matlab_g2image_08_spd.png'), '-dpng');
    close(f);

    fprintf('\n--> SPD is the size-and-elongation factor, analyzed in its own\n');
    fprintf('    geometry.\n\n');
end
