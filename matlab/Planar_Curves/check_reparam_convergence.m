function n_fail = check_reparam_convergence()
%CHECK_REPARAM_CONVERGENCE  Closure convention and order of accuracy gate.
%
%   N_FAIL = CHECK_REPARAM_CONVERGENCE() pins the two invariants of the
%   reparameterisation front-end.  Returns the number of failures (0 = pass).
%   Octave-compatible; run after any change to planar_reparam.m, unique_lndmk.m
%   or octave_compat/csape_octave.m.
%
%   These two gates exist because a fixed-tolerance test would have caught
%   NEITHER of the defects they pin:
%
%     1. CLOSURE.  planar_reparam did not close an open periodic curve, so it
%        silently dropped the closing segment -- 0.8% of arc length on a
%        60-point ellipse.  A tolerance loose enough to pass on closed input
%        would never have noticed.
%
%     2. ORDER OF ACCURACY.  The Octave csape shim faked periodic end
%        conditions with a CLAMPED spline whose end slope was a first-order
%        forward difference.  Arc length still converged -- just at O(h^3)
%        instead of O(h^4), ~80x less accurate at 60 samples.  Only a test that
%        measures the RATE catches that; an absolute threshold absorbs it.
%
%   The Python twin is python/tests/test_reparam_convergence.py; the two must
%   stay in step.
%
%   See also: planar_reparam, SRQD, csape_octave, check_gmmd_parity
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

addpath(fileparts(fileparts(mfilename('fullpath'))));
setup();

n_fail = 0;

% Ellipse semi-axes and the analytically exact perimeter, 4*a*E(e) with
% e^2 = 1 - b^2/a^2, to machine precision.
A = 1.4; B = 0.5;
TRUE_PERIMETER = 6.3088385350476734;

%% ---- Closure convention -------------------------------------------------
% periodic ==> closed, regardless of how the caller spelled the input.
Xopen   = local_ellipse(A, B, 60, false);
Xclosed = local_ellipse(A, B, 60, true);

[Xre_o, L_o] = planar_reparam(Xopen,   40, 'periodic');
[Xre_c, L_c] = planar_reparam(Xclosed, 40, 'periodic');

if L_o == L_c && isequal(Xre_o, Xre_c)
    fprintf('pass  closure: open and closed periodic input agree exactly\n');
else
    fprintf('FAIL  closure: open vs closed differ (dL = %.3e, dX = %.3e)\n', ...
            abs(L_o - L_c), max(max(abs(Xre_o - Xre_c))));
    n_fail = n_fail + 1;
end

relerr = abs(L_o - TRUE_PERIMETER) / TRUE_PERIMETER;
if relerr < 1e-5
    fprintf('pass  closure: arc length is the full perimeter (relerr %.3e)\n', relerr);
else
    fprintf(['FAIL  closure: arc length off by %.3e -- a dropped closing ' ...
             'segment costs ~1/m of the perimeter\n'], relerr);
    n_fail = n_fail + 1;
end

% n+1 landmarks over a closed curve: the last must duplicate the first.
Xre_np1 = planar_reparam(Xopen, 41, 'periodic');
seam = norm(Xre_np1(1,:) - Xre_np1(end,:));
if seam < 1e-12
    fprintf('pass  closure: reparameterised curve closes (seam %.3e)\n', seam);
else
    fprintf('FAIL  closure: reparameterised curve is open (seam %.3e)\n', seam);
    n_fail = n_fail + 1;
end

%% ---- Order of accuracy --------------------------------------------------
samples = [60 120 240 480];
errs = zeros(size(samples));
for k = 1:numel(samples)
    [~, L] = planar_reparam(local_ellipse(A, B, samples(k), false), 40, 'periodic');
    errs(k) = abs(L - TRUE_PERIMETER) / TRUE_PERIMETER;
end
ratios = errs(1:end-1) ./ errs(2:end);

% 2^4 = 16 for O(h^4); 2^3 = 8 for O(h^3).  The threshold sits between them so
% an order regression fails outright instead of being absorbed.
if all(ratios > 12)
    fprintf('pass  order: O(h^4), ratios = [%s]\n', num2str(ratios, '%.1f '));
else
    fprintf(['FAIL  order: ratios = [%s]; a ratio near 8 means one order was ' ...
             'lost at the seam\n'], num2str(ratios, '%.1f '));
    n_fail = n_fail + 1;
end

if all(diff(errs) < 0)
    fprintf('pass  order: error decreases monotonically under refinement\n');
else
    fprintf('FAIL  order: error is not monotonic under refinement\n');
    n_fail = n_fail + 1;
end

% Guards a change that keeps the RATE but shifts the constant.
if errs(3) < 5e-9
    fprintf('pass  order: absolute accuracy floor (relerr %.3e at m=240)\n', errs(3));
else
    fprintf('FAIL  order: relerr %.3e at m=240 exceeds 5e-9\n', errs(3));
    n_fail = n_fail + 1;
end

%% ---- Summary ------------------------------------------------------------
if n_fail == 0
    fprintf('\nPASS: reparameterisation invariants hold.\n');
else
    fprintf('\nFAIL: %d invariant(s) violated.\n', n_fail);
end

end

%% ------------------------------------------------------------------------
function X = local_ellipse(a, b, m, closed)
%LOCAL_ELLIPSE  Ellipse sampled uniformly in ANGLE (non-uniform in arc length).
%   Mirrors _ellipse() in python/tests/test_reparam_convergence.py.
t = linspace(0, 2*pi, m+1); t(end) = [];
X = [a*cos(t)', b*sin(t)'];
if closed
    X = [X; X(1,:)];
end
end
