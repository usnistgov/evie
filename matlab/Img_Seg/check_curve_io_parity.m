function check_curve_io_parity(fixture_dir)
%CHECK_CURVE_IO_PARITY  Cross-surface gate for curve-ensemble I/O.
%
%   CHECK_CURVE_IO_PARITY(FIXTURE_DIR) reads the fixtures written by
%   python/scripts/gen_curve_io_fixture.py and asserts that this surface reads
%   them identically -- same points, same closure flags, same labels, same
%   partition -- then writes a .mat the Python side reads back and checks.
%
%     python python/scripts/gen_curve_io_fixture.py
%     octave --no-gui --quiet matlab/Img_Seg/check_curve_io_parity.m
%     python python/scripts/gen_curve_io_fixture.py --verify
%
%   WHAT THIS IS ACTUALLY GUARDING.  Three things that are easy to get
%   silently wrong across the two surfaces:
%
%     1. OFFSET BASE.  Offsets are 0-based on disk on both sides; MATLAB adds
%        the 1 when slicing.  Store them 1-based here and the same file means
%        two different things to the two surfaces -- every curve shifted by
%        one point, no error anywhere.
%     2. CLOSURE POLICY.  CSV infers, packed states.  A packed flag must
%        override the geometry on both surfaces, or an ensemble changes
%        meaning when it crosses.
%     3. AGREEING TO BE WRONG TOGETHER.  A closed polygon stored without its
%        seam point must read as OPEN on both surfaces.  Neither can tell it
%        from an arc, and the parity that matters is that they agree.
%
%   Octave-runnable by design, like check_gmmd_parity.m -- the CI box has no
%   MATLAB.  Note results accumulate in a cell array rather than via a nested
%   function closing over counters: OCTAVE HAS NO NESTED FUNCTIONS, only
%   subfunctions, which cannot see the caller's variables.
%
%---------------------------------------------------------------------------
%   Authored: Claude Code

if nargin < 1 || isempty(fixture_dir)
    here = fileparts(mfilename('fullpath'));
    fixture_dir = fullfile(here, '..', '..', 'python', 'tests', 'fixtures', 'curve_io');
end
if exist(fixture_dir, 'dir') ~= 7
    error('CHECK_CURVE_IO_PARITY:noFixtures', ...
        ['Fixture directory not found: %s\n' ...
         'Generate it first: python python/scripts/gen_curve_io_fixture.py'], ...
        fixture_dir);
end

addpath(fullfile(fileparts(mfilename('fullpath')), '..'));
fprintf('Curve I/O parity, fixtures from %s\n\n', fixture_dir);

res = cell(0, 3);   % {name, ok, detail}
exp_vals = load(fullfile(fixture_dir, 'expected.mat'));

%% 1. CSV: closure inferred
[pts, cl] = read_curve_csv(fullfile(fixture_dir, 'closed.csv'));
res(end+1,:) = {'csv closed: point count', ...
    size(pts,1) == exp_vals.n_closed_pts, ...
    sprintf('%d vs %d', size(pts,1), exp_vals.n_closed_pts)};
res(end+1,:) = {'csv closed: flag', cl == true, 'inferred open'};
res(end+1,:) = {'csv closed: coordinates', ...
    max(max(abs(pts - exp_vals.closed_pts))) < 1e-12, 'coordinates differ'};

[~, cl] = read_curve_csv(fullfile(fixture_dir, 'open.csv'));
res(end+1,:) = {'csv open: flag', cl == false, 'inferred closed'};

[~, cl] = read_curve_csv(fullfile(fixture_dir, 'noseam.csv'));
res(end+1,:) = {'csv seamless polygon reads OPEN on both surfaces', ...
    cl == false, 'inferred closed -- policy divergence'};

%% 2. Packed .mat written by Python
[curves, closed, labels] = read_curves_mat(fullfile(fixture_dir, 'from_python.mat'));
res(end+1,:) = {'packed: curve count', ...
    numel(curves) == exp_vals.n_curves, ...
    sprintf('%d vs %d', numel(curves), exp_vals.n_curves)};
res(end+1,:) = {'packed: closure flags', ...
    isequal(closed(:), logical(exp_vals.closed(:))), 'flags differ'};

exp_labels = exp_vals.labels(:);
got_labels = labels(:);
lab_ok = numel(exp_labels) == numel(got_labels);
if lab_ok
    for i = 1:numel(exp_labels)
        if ~strcmp(strtrim(char(got_labels{i})), strtrim(char(exp_labels{i})))
            lab_ok = false; break
        end
    end
end
res(end+1,:) = {'packed: labels', lab_ok, 'labels differ'};

% Offset base: 1-based against Python's 0-based shifts every curve by a point.
ok_pts = numel(curves) == exp_vals.n_curves;
if ok_pts
    for i = 1:numel(curves)
        want = exp_vals.(sprintf('curve%d', i));
        if ~isequal(size(curves{i}), size(want)) || ...
                max(max(abs(curves{i} - want))) > 1e-12
            ok_pts = false; break
        end
    end
end
res(end+1,:) = {'packed: every point matches (offset base agrees)', ok_pts, ...
    'coordinates differ -- check the 0-based/1-based offset convention'};

%% 3. A stored flag overrides the geometry
[c2, cl2] = read_curves_mat(fullfile(fixture_dir, 'flagged.mat'));
geom_closed = norm(c2{1}(1,:) - c2{1}(end,:)) <= 1e-10;
res(end+1,:) = {'packed flag is authoritative over geometry', ...
    cl2(1) == true && ~geom_closed, ...
    'the stored flag did not override the coordinates'};

%% 4. split_by_closure partitions the way Python does
parts = split_by_closure(curves, closed, labels);
n_c = 0; n_o = 0;
if isfield(parts, 'closed'), n_c = numel(parts.closed.curves); end
if isfield(parts, 'open'),   n_o = numel(parts.open.curves);   end
res(end+1,:) = {'split_by_closure counts', ...
    n_c == exp_vals.n_split_closed && n_o == exp_vals.n_split_open, ...
    sprintf('%d/%d vs %d/%d', n_c, n_o, ...
            exp_vals.n_split_closed, exp_vals.n_split_open)};

%% 5. A generic .mat is refused, not guessed at
threw = false;
try
    read_curves_mat(fullfile(fixture_dir, 'generic.mat'));
catch
    threw = true;
end
res(end+1,:) = {'a generic .mat is refused', threw, ...
    'read something it should not have'};

%% 5b. A format variable of the wrong type is refused before anything loads
%  (a Java object or class instance in a .mat runs code on load in MATLAB;
%  the reader types each variable from the file header first)
bad_path = [tempname() '.mat'];
bad = struct('format', 'evie-curves-1', 'xy', struct('not', 'coordinates'), ...
             'offsets', [0; 1], 'closed', true);   % fields, not workspace names
save('-v7', bad_path, '-struct', 'bad');
bad_id = '';
try
    read_curves_mat(bad_path);
catch err
    bad_id = err.identifier;
end
delete(bad_path);
res(end+1,:) = {'a format variable of the wrong type is refused unloaded', ...
    strcmp(bad_id, 'READ_CURVES_MAT:unexpectedType'), ...
    sprintf('got error id ''%s''', bad_id)};

%% 6. Write a .mat for Python to verify the other direction
out_path = fullfile(fixture_dir, 'from_matlab.mat');
write_curves_mat(out_path, curves, closed, labels, struct('surface', 'octave'));
res(end+1,:) = {'wrote from_matlab.mat for the Python side', ...
    exist(out_path, 'file') == 2, 'write failed'};

%% Summary
n_fail = 0;
for k = 1:size(res, 1)
    if res{k,2}
        fprintf('  PASS  %s\n', res{k,1});
    else
        fprintf('  FAIL  %s -- %s\n', res{k,1}, res{k,3});
        n_fail = n_fail + 1;
    end
end
fprintf('\n%d passed, %d failed\n', size(res,1) - n_fail, n_fail);
if n_fail > 0
    error('CHECK_CURVE_IO_PARITY:failed', '%d parity check(s) failed', n_fail);
end
fprintf(['PASS -- both surfaces read the same ensemble identically.\n' ...
         'Now run: python python/scripts/gen_curve_io_fixture.py --verify\n']);

end
