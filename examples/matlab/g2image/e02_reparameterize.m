function e02_reparameterize()
%E02_REPARAMETERIZE  G2Image step 2 -- a common arc-length parameterization.
%
%   Segmentation returns curves of different lengths with points wherever the
%   contour tracer happened to land. Nothing can be compared in that state.
%   This step resamples each curve to a fixed number of landmarks, equally
%   spaced in ARC LENGTH, which is what makes two shapes points in one space.
%
%   Two things worth seeing rather than being told:
%
%   1. CLOSURE IS RAW OR IMPLIED, NEVER GUESSED. Asking for 'periodic' *means*
%      a closed curve: an open input is closed for you. Geometry cannot tell a
%      polygon missing its seam from a genuine arc, so the convention is
%      stated rather than inferred.
%   2. ARC LENGTH CONVERGES AT O(h^4). This refines the sampling and prints
%      the ratio, which should sit near 16 per doubling. The gate
%      check_reparam_convergence.m asserts the RATE, not a tolerance, so an
%      order loss cannot be absorbed silently.
%
%   ⚠ That gate exists because it happened: the Octave csape shim once faked
%   periodicity with a clamped spline whose end slope was a first-order
%   difference, costing a full order of accuracy at the seam. Real MATLAB
%   csape was never affected.
%
%   Twin of examples/python/g2image/02_reparameterize.py.

    S = shared_setup('seg');

    fprintf('\n%s\ng2image/e02  Arc-length reparameterization\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    % ---- a real curve from the ensemble ------------------------------------
    lens = cellfun(@(b) size(b,1), S.bnd);
    [~, k] = max(lens);
    raw = S.bnd{k};
    % NOTE the argument order: MATLAB is planar_reparam(X, n, conds) while the
    % Python twin is arc_length_reparam(n_re, X, conds) -- the curve and the
    % landmark count are swapped between the languages.
    Xre = planar_reparam(raw, S.n_re, 'periodic');

    fprintf('raw curve      : %d points, unevenly spaced\n', size(raw,1));
    fprintf('reparameterized: %d points, equal arc length\n', size(Xre,1));

    cv = @(c) std(sqrt(sum(diff(c,1,1).^2, 2))) / mean(sqrt(sum(diff(c,1,1).^2, 2)));

    % On a SMOOTH curve the property is unambiguous: chords approximate arcs.
    smooth = local_ellipse(400);
    smooth_re = planar_reparam(smooth, S.n_re, 'periodic');
    fprintf('\nchord-spacing coefficient of variation\n');
    fprintf('  smooth ellipse   before %.4f   after %.6f\n', ...
            cv(smooth), cv(smooth_re));
    fprintf('  segmented curve  before %.4f   after %.4f\n', cv(raw), cv(Xre));
    fprintf(['\n  The ellipse collapses to ~1e-4. The real boundary does NOT\n' ...
             '  go to zero, and that is not a failure: chord length\n' ...
             '  under-measures arc length wherever the curve turns inside one\n' ...
             '  landmark spacing. Raise n_re and watch it fall:\n']);
    for n = [100 200 400 800 1600]
        fprintf('      n_re=%5d  CV=%.4f\n', n, cv(planar_reparam(raw, n, 'periodic')));
    end

    % ---- the O(h^4) claim, measured ---------------------------------------
    exact = 9.688448220547675;    % perimeter of the a=2, b=1 ellipse
    fprintf('\narc length of an ellipse (a=2, b=1) as sampling is refined:\n');
    fprintf('  exact perimeter = %.12f\n\n', exact);
    fprintf('  %6s  %18s  %12s  %7s\n', 'm', 'computed', 'error', 'ratio');
    prev = NaN;
    for m = [60 120 240 480]
        [~, L] = planar_reparam(local_ellipse(4*m), m, 'periodic');
        err = abs(sum(L) - exact);
        if isnan(prev)
            fprintf('  %6d  %18.12f  %12.3e  %7s\n', m, sum(L), err, '--');
        else
            fprintf('  %6d  %18.12f  %12.3e  %7.2f\n', m, sum(L), err, prev/err);
        end
        prev = err;
    end
    fprintf(['\n  The first ratios sit near 16, which is O(h^4); O(h^3) would\n' ...
             '  give 8. A late ratio running high means the error has reached\n' ...
             '  machine precision -- a refinement study stops meaning anything\n' ...
             '  there.\n']);

    % ---- periodic implies closed ------------------------------------------
    arc = local_ellipse(64);
    arc = arc(1:end-1, :);               % drop the duplicated seam point
    gap_in = norm(arc(1,:) - arc(end,:));
    closed = planar_reparam(arc, 64, 'periodic');
    gap_out = norm(closed(1,:) - closed(end,:));
    fprintf('\nperiodic implies closed:\n');
    fprintf('  seam gap in  : %.6f  (open input)\n', gap_in);
    fprintf('  seam gap out : %.6f  (closed for you, deliberately)\n', gap_out);

    % ---- figure ------------------------------------------------------------
    f = example_figure();
    subplot(1,2,1);
    plot(raw(:,1), raw(:,2), '.-', 'Color', [.55 .55 .55], 'MarkerSize', 3);
    axis equal; title(sprintf('raw contour (%d pts, uneven)', size(raw,1)));
    subplot(1,2,2);
    plot(Xre(:,1), Xre(:,2), '.-', 'Color', [0.43 0.64 0.38], 'MarkerSize', 5);
    axis equal; title(sprintf('reparameterized (%d pts)', size(Xre,1)));
    print(f, fullfile(S.out_dir, 'matlab_g2image_02_reparameterize.png'), '-dpng');
    close(f);

    fprintf('\n--> Equal arc-length spacing is what makes two curves\n');
    fprintf('    comparable at all.\n\n');
end


function X = local_ellipse(n)
%LOCAL_ELLIPSE  Closed a=2, b=1 ellipse with the seam point duplicated.
    t = linspace(0, 2*pi, n + 1)';
    X = [2*cos(t), sin(t)];
end
