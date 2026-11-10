function n_fail = check_witness_cell_parity()
%CHECK_WITNESS_CELL_PARITY  Cross-surface gate for witness_cell and the titles.
%
%   N_FAIL = CHECK_WITNESS_CELL_PARITY() evaluates WITNESS_CELL on the grids
%   that python/tests/test_witness_cell.py uses (TestWitnessCell), and
%   compares each answer with the one the Python twin, evie.mmd.witness_cell,
%   gives there.  It then draws PLOT_WITNESS on a small synthetic pair, with
%   and without 'Cell', and reads the titles back: the Grassmannian titles
%   name r and n_re, the SPD titles leave r out (the SPD witness does not
%   depend on r), and with no cell the old "last feasible grid point" stays.
%
%   Returns the number of failed comparisons (0 = all pass).
%   Octave-compatible; figures are invisible and closed afterwards.
%
%   See also: witness_cell, plot_witness, shapemmd
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: MMD/ -> matlab/ on path, then setup() (EBC script pattern)
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup();

n_fail = 0;

% ---- witness_cell: the fixtures of test_witness_cell.py ----------------
r_vals = [10 25 75];  nre_vals = [500 1000];
full = ones(3, 2, 2);
n_fail = n_fail + report('full grid -> last cell', ...
    cellof(r_vals, nre_vals, full), [75 1000]);

g = full;  g(3, 2, :) = NaN;                  % last r infeasible at n_re 1000
n_fail = n_fail + report('infeasible last r -> previous r', ...
    cellof(r_vals, nre_vals, g), [25 1000]);

g = NaN(3, 2, 2);  g(1:2, 1, :) = 1;          % whole last column skipped
n_fail = n_fail + report('empty last column -> previous column', ...
    cellof(r_vals, nre_vals, g), [25 500]);

n_fail = n_fail + report('nothing tested -> empty', ...
    cellof(r_vals, nre_vals, NaN(3, 2, 2)), []);

n_fail = n_fail + report('loop order, not value order', ...
    cellof([75 10], [1000 500], ones(2, 2, 1)), [10 500]);

n_fail = n_fail + report('single channel, 2-D rslt', ...
    cellof([2 3], [40], [1; NaN]), [2 40]);

try
    witness_cell([2 3], [40 60], ones(2, 1, 1));
    fprintf('shape mismatch raises: FAIL (no error)\n');
    n_fail = n_fail + 1;
catch err
    n_fail = n_fail + report('shape mismatch raises', ...
        double(strcmp(err.identifier, 'witness_cell:shape')), 1);
end

% ---- plot_witness titles ------------------------------------------------
old_vis = get(0, 'defaultfigurevisible');
set(0, 'defaultfigurevisible', 'off');
close all;
SST1 = toy_sst(4, 1);  SST2 = toy_sst(3, 2);
w1 = [0.2 -0.1; -0.3 0.4; 0.1 0.1; -0.2 -0.4];
w2 = [-0.1 0.3; 0.2 -0.2; 0.05 0.1];
plot_witness(SST1, SST2, w1, w2, 'both', [], {'a', 'b'}, ...
             'Cell', [3 40], 'Scale', 2);
t = all_text();
n_fail = n_fail + has('gr suptitle names r, n_re, scale', t, ...
    'Grassmannian witness --- r 3, n_{re} 40, scale 2');
n_fail = n_fail + has('spd suptitle leaves r out', t, ...
    'SPD witness --- n_{re} 40, scale 2');
n_fail = n_fail + has('gr histogram title', t, ...
    'Grassmannian Witness Distribution --- r 3, n_{re} 40, scale 2');
close all;
plot_witness(SST1, SST2, w1(:, 1), w2(:, 1), 'gr', [], {'a', 'b'});
n_fail = n_fail + has('no cell keeps the old title', all_text(), ...
    'Grassmannian witness --- last feasible grid point');
close all;
set(0, 'defaultfigurevisible', old_vis);

if n_fail == 0
    fprintf('\nPASS - witness_cell and the witness titles match the Python twin\n');
else
    fprintf('\n%d FAILURES\n', n_fail);
end

end

function c = cellof(r_vals, nre_vals, rslt)
%CELLOF  witness_cell's answer as one row ([] when nothing was tested).
    [r, n_re] = witness_cell(r_vals, nre_vals, rslt);
    c = [r, n_re];
end

function S = toy_sst(n, seed)
%TOY_SST  n closed 8-point curves with the fields plot_witness reads.
    t = linspace(0, 2*pi, 9)';  t = t(1:8);
    S.Xre = zeros(8, 2, n);
    for i = 1:n
        rad = 1 + 0.1*sin((seed + i)*t);
        S.Xre(:, :, i) = [rad.*cos(t), rad.*sin(t)];
    end
    S.Xapprx = S.Xre;
    S.evals = ones(n, 2);
end

function t = all_text()
%ALL_TEXT  Every title and text string in the open figures.
    h = [findall(0, 'Type', 'text'); findall(0, 'Type', 'title')];
    t = {};
    for k = 1:numel(h)
        s = get(h(k), 'String');
        if iscell(s), s = strjoin(s, ' '); end
        t{end+1} = s; %#ok<AGROW>
    end
end

function bad = has(name, strings, want)
%HAS  Pass when WANT is one of STRINGS.
    if any(strcmp(strings, want))
        fprintf('%s: PASS\n', name);  bad = 0;
    else
        fprintf('%s: FAIL (no title "%s")\n', name, want);  bad = 1;
    end
end

function bad = report(name, got, expected)
%REPORT  Compare one answer with the Python twin's (exact equality).
    if isequal(got, expected)
        fprintf('%s: PASS\n', name);  bad = 0;
    else
        fprintf('%s: FAIL (got %s, expected %s)\n', name, ...
                mat2str(got), mat2str(expected));
        bad = 1;
    end
end
