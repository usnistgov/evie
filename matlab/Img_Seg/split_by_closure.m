function parts = split_by_closure(curves, closed, labels)
%SPLIT_BY_CLOSURE  Partition a curve ensemble into its closed and open parts.
%
%   PARTS = SPLIT_BY_CLOSURE(CURVES, CLOSED) returns a struct with fields
%   .closed and .open, each holding .curves and .labels for that part.  A
%   field is present only when that part is non-empty.
%   PARTS = SPLIT_BY_CLOSURE(CURVES, CLOSED, LABELS) carries labels through.
%
%   WHY THIS EXISTS.  Closed and open curves are different objects adhering to
%   different constraints, so the intrinsic mean of a set containing both has
%   no meaningful interpretation -- a Karcher mean would be averaging across a
%   constraint boundary the submanifold structure exists to respect.  An
%   ensemble is therefore ONE coordinate chart and ONE closure type.  SRQD
%   refuses a mixed ensemble; this is the remedy it names.
%
%   Run each part separately, with its own reference shape, intrinsic mean and
%   PGA basis:
%
%     parts = split_by_closure(curves, closed);
%     SST_c = SRQD(parts.closed.curves, n_re, 'periodic');
%     SST_o = SRQD(parts.open.curves,   n_re, 'variational');
%
%   Comparing two specimens then means comparing closed against closed and
%   open against open -- two independent tests.  Combining them properly is
%   open work; see the PMD outline.
%
%   Python twin: evie.curve_io.split_by_closure.
%
%   See also: read_curves_mat, read_curve_csv, SRQD
%
%---------------------------------------------------------------------------
%   Authored: Claude Code

if nargin < 3 || isempty(labels)
    labels = repmat({'curves'}, numel(curves), 1);
end
closed = logical(closed(:));
labels = labels(:);

if numel(closed) ~= numel(curves)
    error('SPLIT_BY_CLOSURE:closedLength', ...
        '%d closure flags for %d curves.', numel(closed), numel(curves));
end

parts = struct();
if any(closed)
    parts.closed.curves = curves(closed);
    parts.closed.labels = labels(closed);
end
if any(~closed)
    parts.open.curves = curves(~closed);
    parts.open.labels = labels(~closed);
end

end
