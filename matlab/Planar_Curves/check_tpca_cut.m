function check_tpca_cut()
%CHECK_TPCA_CUT  Cut-locus removal across two ensembles (sst_tPCA, params.cut).
%
%   Two ensembles of gentle two-lobe shapes, each with one 24-lobe shape past
%   the convexity radius pi/4: at n_re = 48 it sits 0.88 from the pooled mean,
%   the two-lobe shapes 0.13.  The phase is fixed on purpose: 48 landmarks
%   sample 24 lobes at two points each, and at other phases they can miss the
%   lobes (at phase 1.5 the same shape measures 0.14).  Checks that:
%     1. removal is off by default and every shape is kept;
%     2. with params.cut = true exactly the two 24-lobe shapes go, each from
%        its own side (.kept), every sample-indexed field stays in step, and
%        no survivor is past pi/4 from the recomputed mean;
%     3. a side left with fewer than 2 shapes is refused (sst_tPCA:cutTooFew).
%
%   Python builds the same curves in
%   test_sst_tpca_cut.py::test_same_survivors_as_the_matlab_check and asserts
%   the same survivors, so both languages are held to one answer.
%   Runs under Octave.

if ~exist('sst_tPCA', 'file')
    addpath(fullfile(fileparts(mfilename('fullpath')), '..'));
    setup();
end

N_RE = 48; R = 4;
params = struct('sig', -1, 'shuff', 5, 'alpha', 0.05);
[X1, X2] = fixture();

% 1. off by default
[a1, a2] = sst_tPCA(R, N_RE, X1, X2, params, 'periodic');
assert(size(a1.Xstnd, 3) == 8 && size(a2.Xstnd, 3) == 8, ...
       'with cut off every shape must be kept');
assert(~isfield(a1, 'kept') && ~isfield(a2, 'kept'), ...
       '.kept appears only when shapes were removed');

% 2. on: the two 24-lobe shapes go, each from its own side
params.cut = true;
[s1, s2, X0] = sst_tPCA(R, N_RE, X1, X2, params, 'periodic');
expected = [true(7, 1); false];
assert(isequal(s1.kept(:), expected), 'wrong survivors in ensemble 1');
assert(isequal(s2.kept(:), expected), 'wrong survivors in ensemble 2');
parts = {s1, s2};
for k = 1:2
    s = parts{k}; n = size(s.Xstnd, 3);
    assert(size(s.Xre, 3) == n && size(s.P, 3) == n && size(s.evals, 1) == n ...
           && size(s.b, 1) == n && size(s.gr_coords, 2) == n ...
           && size(s.spd_coords, 2) == n && numel(s.dGr) == n ...
           && numel(s.dSPD) == n && numel(s.dProd) == n, ...
           'a sample-indexed field is out of step with the survivors');
end
[~, ~, ~, dist] = Gr_PGA(X0, cat(3, s1.Xstnd, s2.Xstnd), R);
assert(all(dist < pi/4), 'a survivor is still past pi/4');

% 3. a side left with one shape is refused
X1g = [X1(1), X1(8), {harmonic(24, 0.95, 0.5)}];
refused = false;
try
    sst_tPCA(R, N_RE, X1g, X2(1:7), params, 'periodic');
catch err
    assert(strcmp(err.identifier, 'sst_tPCA:cutTooFew'), ...
           ['unexpected error: ' err.message]);
    refused = true;
end
assert(refused, 'a side left with one shape must be refused');

fprintf('check_tpca_cut: 3/3 passed\n');
end

function [X1, X2] = fixture()
X1 = cell(1, 8); X2 = cell(1, 8);
for i = 1:7
    X1{i} = harmonic(2, 0.08, 0.9 * i);
    X2{i} = harmonic(2, 0.08, 0.9 * i + 0.4);
end
X1{8} = harmonic(24, 0.95, 0.5);
X2{8} = harmonic(24, 0.95, 0.5);
end

function c = harmonic(k, amp, phase)
% closed curve with k radial lobes: 160 points, centered, first point repeated
m = 160;
t = (0:m-1)' / m * 2 * pi;
rad = 1 + amp * cos(k * t + phase);
p = [rad .* cos(t), rad .* sin(t)];
p = p - mean(p, 1);
c = [p; p(1, :)];
end
