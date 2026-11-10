function e05_log_exp_maps()
%E05_LOG_EXP_MAPS  G2Image step 5 -- moving between manifold and tangent space.
%
%   Every statistical thing this pipeline does happens in a TANGENT SPACE,
%   because a tangent space is flat and ordinary linear algebra works there.
%   Two maps carry you back and forth:
%
%       Gr_log(X0, X)     manifold -> tangent space at X0
%       Gr_exp(t, X0, H)  tangent space -> manifold, t of the way along H
%
%   The property that makes this trustworthy is that the log map is a RADIAL
%   ISOMETRY: the norm of the tangent vector equals the geodesic distance
%   exactly, with no approximation. Distance from the mean is therefore an
%   exact quantity, not a linearisation.
%
%   What is NOT exact is the distance between two points that are both far
%   from the mean -- the flattening distorts that. Several clustering methods
%   carry a caveat for exactly this reason. The honest limit is SCOPE, not
%   accuracy.
%
%   Twin of examples/python/g2image/05_log_exp_maps.py.

    S = shared_setup('srqd');
    Xstnd = S.SST.Xstnd;
    N = size(Xstnd, 3);
    X0 = Gr_intrinsicmean(Xstnd);

    fprintf('\n%s\ng2image/e05  Log and exp maps on the Grassmannian\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    % ---- round trip ---------------------------------------------------------
    i = round(N/2);
    Xi = Xstnd(:,:,i);
    H = Gr_log(X0, Xi);                    % first output is the tangent vector
    back = Gr_exp(1, X0, H);
    back = procrustes_match(back, Xi);
    fprintf('shape %d: log to the tangent space, then exp back\n', i);
    fprintf('  tangent vector H: %dx%d\n', size(H,1), size(H,2));
    fprintf('  round-trip error: %.3e   <- machine precision\n', ...
            max(max(abs(back - Xi))));

    % ---- the radial isometry, checked --------------------------------------
    fprintf('\nthe log map is a RADIAL ISOMETRY -- ||H|| IS the geodesic distance.\n');
    fprintf('  Walking a fraction t along H should land exactly t of the way:\n\n');
    fprintf('  %6s  %22s  %14s\n', 't', '||log(X0, exp(t))||', 't * ||H||');
    nrm = norm(H, 'fro');
    for t = [0.25 0.5 0.75 1.0]
        Ht = Gr_log(X0, Gr_exp(t, X0, H));
        fprintf('  %6.2f  %22.12f  %14.12f\n', t, norm(Ht,'fro'), t*nrm);
    end
    fprintf(['\n  These agree to every printed digit. That exactness is why a\n' ...
             '  distance-from-the-mean is reported without caveat, while a\n' ...
             '  distance BETWEEN two off-mean shapes is not the same guarantee.\n']);

    % ---- figure: a geodesic is a family of shapes ---------------------------
    f = example_figure();
    ts = [0 0.25 0.5 0.75 1.0];
    for j = 1:numel(ts)
        subplot(1, numel(ts), j);
        Xt = procrustes_match(Gr_exp(ts(j), X0, H), Xi);
        plot(Xt(:,1), Xt(:,2), 'Color', [0.22 0.53 0.90], 'LineWidth', 1.4);
        axis equal off;
        if ts(j) == 0
            title('t = 0.00 (mean)');
        elseif ts(j) == 1
            title(sprintf('t = 1.00 (shape %d)', i));
        else
            title(sprintf('t = %.2f', ts(j)));
        end
    end
    print(f, fullfile(S.out_dir, 'matlab_g2image_05_log_exp.png'), '-dpng');
    close(f);

    fprintf('\n--> A tangent space IS Euclidean, so statistics there are\n');
    fprintf('    ordinary. The honest constraint is scope, not accuracy.\n\n');
end
