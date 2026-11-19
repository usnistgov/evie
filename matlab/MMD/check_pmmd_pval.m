function n_fail = check_pmmd_pval()
%CHECK_PMMD_PVAL  pMMD and shapemmd return each test's p-value.
%
%   N_FAIL = CHECK_PMMD_PVAL() runs pMMD and shapemmd on small synthetic
%   ensembles and checks the p-value output against the decision and the
%   critical value they already return:
%     - one p-value per test, on the (1 + b)/(1 + B) grid of mmdTestBoot;
%     - a test rejects exactly when its p-value is <= alpha, and exactly
%       when its statistic exceeds its critical value;
%     - 'gr' alone and 'spd' alone reproduce the two-test run's first and
%       second test (the same seeds), in one-column outputs;
%     - shapemmd's pVal has MMD's size and is NaN exactly where no test ran.
%
%   Returns the number of failed checks (0 = all pass).  Octave-compatible:
%   under Octave the kernel distance is 'squaredeuclidean', since Octave's
%   pdist2 has no 'fastsquaredeuclidean'.
%
%   See also: pMMD, shapemmd, mmdTestBoot
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: MMD/ -> matlab/ on path, then setup() (EBC script pattern)
addpath(fileparts(fileparts(mfilename('fullpath'))));
[~, is_octave] = setup();

n_fail = 0;
alpha = 0.05;  B = 199;
params = struct('sig', -1, 'shuff', B, 'alpha', alpha, 'version', 'custom', ...
                'stnd', false, 'seed', 42);
if is_octave
    params.nml_dist = 'squaredeuclidean';
end

% ---- pMMD: deterministic coordinates, shifted in the Grassmannian block ---
% so the first test rejects and the second fails to reject.
r = 4;  N1 = 14;  N2 = 12;
T1 = sin((1:r)' * (1:N1) / 3);        T2 = sin((1:r)' * (1:N2) / 3 + 0.7) + 1.5;
S1 = cos((1:3)' * (1:N1) / 5);        S2 = cos((1:3)' * (1:N2) / 5 + 0.1);

[rs, st, th, ~, ~, pv] = pMMD(T1, S1, T2, S2, params);
n_fail = n_fail + check('two tests, one p-value each', ...
    numel(pv) == 2 && all(isfinite(pv)));
n_fail = n_fail + check('the fixture holds a reject and a fail-to-reject', ...
    isequal(rs == 1, [false true]));
n_fail = n_fail + check('p-values on the (1 + b)/(1 + B) grid', on_grid(pv, B));
n_fail = n_fail + check('reject exactly when pval <= alpha', ...
    isequal(rs == 1, pv > alpha));
n_fail = n_fail + check('reject exactly when MMD > critical value', ...
    isequal(rs == 1, ~(st > th)));

pg = params;  pg.test = 'gr';
[rg, sg, tg, w1g, ~, pvg] = pMMD(T1, S1, T2, S2, pg);
n_fail = n_fail + check('gr alone: one column, the first test', ...
    numel(pvg) == 1 && size(w1g, 2) == 1 && ...
    isequal([rg, sg, tg, pvg], [rs(1), st(1), th(1), pv(1)]));

ps = params;  ps.test = 'spd';
[rp, sp, tp, w1p, ~, pvp] = pMMD(T1, S1, T2, S2, ps);
n_fail = n_fail + check('spd alone: one column, the second test (seed + 1)', ...
    numel(pvp) == 1 && size(w1p, 2) == 1 && ...
    isequal([rp, sp, tp, pvp], [rs(2), st(2), th(2), pv(2)]));

% ---- shapemmd: one skipped cell (r > d(n_re - d)) and tested cells ------
X1 = toy_curves(12, 0.10, 0.0);   X2 = toy_curves(12, 0.25, 0.4);
sm = params;  sm.ref_shape = @chiral_reference;  sm.traversal = 'either';
r_vals = [2 4 21];  nre_vals = [12 30];   % r = 21 > 2*(12 - 2) at n_re = 12
[M, R, ~, ~, ~, ~, ~, ~, ~, ~, ~, P] = ...
    shapemmd(r_vals, nre_vals, X1, X2, sm, 'periodic');
ran = ~isnan(M);
n_fail = n_fail + check('pVal has the size of MMD', isequal(size(P), size(M)));
n_fail = n_fail + check('pVal is NaN exactly where no test ran', ...
    isequal(isnan(P), ~ran) && any(~ran(:)) && any(ran(:)));
n_fail = n_fail + check('grid: reject exactly when pVal <= alpha', ...
    isequal(R(ran) == 1, P(ran) > alpha));
n_fail = n_fail + check('grid: p-values on the (1 + b)/(1 + B) grid', on_grid(P(ran), B));

% ---- one large r no longer skips a whole n_re column ---------------------
% 24 shapes in all.  At n_re = 30, r = 30 exceeds N but not d(n_re - d) = 56,
% so its cells are skipped one by one while r = 2 and 4 are tested, with the
% answers they get with no larger r in the grid (the leading PGA directions
% do not depend on how many are computed).  Until 2026-11-18 the whole column
% was skipped.  Twin of python/tests/test_feasible_cells.py.
rb = [2 4 30];  nb = 30;
Mb = shapemmd(rb, nb, X1, X2, sm, 'periodic');
Ma = shapemmd([2 4], nb, X1, X2, sm, 'periodic');
tested = reshape(Mb(1:2, 1, :), [], 1);  alone = reshape(Ma(:, 1, :), [], 1);
n_fail = n_fail + check('feasible cells: r = 2, 4 tested beside r = 30 > N', ...
    all(isfinite(tested)) && all(isnan(reshape(Mb(3, 1, :), [], 1))));
n_fail = n_fail + check('feasible cells: a tested cell keeps its answer', ...
    max(abs(tested - alone)) <= 1e-9 * max(abs(alone)));
Gb = shapegMMD(rb, nb, X1, X2, sm, 'periodic');
Ga = shapegMMD([2 4], nb, X1, X2, sm, 'periodic');
n_fail = n_fail + check('feasible cells (gMMD): the gate runs beside r = 30 > N', ...
    all(isfinite(Gb(1:2, 1, 1))) && isnan(Gb(3, 1, 1)));
n_fail = n_fail + check('feasible cells (gMMD): a tested cell keeps its answer', ...
    max(abs(Gb(1:2, 1, 1) - Ga(:, 1, 1))) <= 1e-9 * max(abs(Ga(:, 1, 1))));

if n_fail == 0
    fprintf('\nPASS - pMMD and shapemmd return p-values that agree with their decisions\n');
else
    fprintf('\n%d FAILURES\n', n_fail);
end

end

function X = toy_curves(n, amp, phase)
%TOY_CURVES  n closed curves of 60 points, a perturbed circle, each its own.
    t = linspace(0, 2*pi, 61)';  t = t(1:60);
    X = cell(1, n);
    for i = 1:n
        rad = 1 + amp*sin(3*t + phase + 0.37*i) + 0.05*cos(2*t + 0.11*i);
        X{i} = [rad.*cos(t), 0.8*rad.*sin(t)];
    end
end

function ok = on_grid(p, B)
%ON_GRID  Every p in {1, ..., B + 1}/(B + 1).
    q = p(:) * (B + 1);
    ok = all(abs(q - round(q)) < 1e-9) && all(q >= 1 - 1e-9) && all(q <= B + 1 + 1e-9);
end

function bad = check(name, ok)
%CHECK  Print PASS or FAIL for one named condition.
    if ok
        fprintf('%s: PASS\n', name);  bad = 0;
    else
        fprintf('%s: FAIL\n', name);  bad = 1;
    end
end
