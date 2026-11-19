function write_curves_mat(fpath, curves, closed, labels, meta)
%WRITE_CURVES_MAT  Write a packed curve ensemble.
%
%   WRITE_CURVES_MAT(FPATH, CURVES, CLOSED) writes a cell array of M-by-D
%   point arrays with a per-curve closure flag.
%   WRITE_CURVES_MAT(FPATH, CURVES, CLOSED, LABELS) also records an ensemble
%   label per curve (the subdirectory convention, so MMD's two groups keep
%   working when a single file carries both).
%   WRITE_CURVES_MAT(..., META) attaches a free-form struct (units, tool,
%   provenance).
%
%   CLOSED IS REQUIRED, and that is the point of the format.  Geometry cannot
%   distinguish a closed polygon missing its seam point from a genuine arc, so
%   a producer who knows must be able to say so.  A stored flag is
%   authoritative and overrides what the coordinates look like.
%
%   LAYOUT -- the same logical layout as the Python .npz twin, so the two
%   languages describe an ensemble identically:
%
%     format  - char    'evie-curves-1'
%     xy      - (M x D) every point, concatenated
%     offsets - (N+1 x 1) curve i is xy(offsets(i)+1 : offsets(i+1), :)
%     closed  - (N x 1) logical
%     labels  - (N x 1) cell of char
%     meta    - struct
%
%   Offsets are 0-based on disk, matching the Python side exactly; the +1 in
%   the slice above is the only MATLAB-side adjustment.  Storing 1-based
%   offsets would make the same file mean different things to the two
%   languages, which is precisely the class of bug parity exists to prevent.
%
%   Python twin: evie.curve_io.write_curves_npz.  Python reads and writes this
%   .mat form too (via scipy.io), so an ensemble can cross between the languages
%   without conversion.  MATLAB does not read .npz.
%
%   See also: read_curves_mat, read_curve_csv, split_by_closure
%
%---------------------------------------------------------------------------
%   Authored: Claude Code

if nargin < 4 || isempty(labels), labels = {}; end
if nargin < 5, meta = struct(); end

if ~iscell(curves) || isempty(curves)
    error('WRITE_CURVES_MAT:noCurves', ...
        'curves must be a non-empty cell array of M-by-D point arrays.');
end
N = numel(curves);

D = size(curves{1}, 2);
for i = 1:N
    if ~isnumeric(curves{i}) || size(curves{i}, 2) ~= D
        error('WRITE_CURVES_MAT:ragged', ...
            'curve %d has %d columns; expected %d for the whole ensemble.', ...
            i, size(curves{i}, 2), D);
    end
end

closed = logical(closed(:));
if numel(closed) ~= N
    error('WRITE_CURVES_MAT:closedLength', ...
        ['closed must carry one flag per curve: %d flags for %d curves. ' ...
         'It is required -- a packed file states closure rather than ' ...
         'leaving it to be guessed.'], numel(closed), N);
end

if isempty(labels)
    labels = repmat({'curves'}, N, 1);
end
labels = labels(:);
if numel(labels) ~= N
    error('WRITE_CURVES_MAT:labelLength', ...
        '%d labels for %d curves.', numel(labels), N);
end

counts  = cellfun(@(c) size(c,1), curves);
offsets = [0; cumsum(counts(:))];        % 0-based, see header
xy      = vertcat(curves{:});

S = struct();
S.format  = 'evie-curves-1';
S.xy      = xy;
S.offsets = offsets;
S.closed  = closed;
S.labels  = labels;
S.meta    = meta;

% -v7 is the MAT format scipy.io.loadmat reads; -v7.3 is HDF5 and it does not.
save(fpath, '-struct', 'S', '-v7');

end
