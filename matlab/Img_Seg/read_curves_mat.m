function [curves, closed, labels, meta] = read_curves_mat(fpath)
%READ_CURVES_MAT  Read a packed curve ensemble written by write_curves_mat.
%
%   [CURVES, CLOSED, LABELS, META] = READ_CURVES_MAT(FPATH)
%
%   CLOSED comes from the file and is authoritative -- it is not re-inferred
%   from the coordinates.  That is the whole reason the packed format exists:
%   a closed polygon stored without its repeated seam point is geometrically
%   indistinguishable from an arc, so only the producer can say which it is.
%
%   A .mat is a generic container, so this refuses one that does not identify
%   itself as a curve ensemble rather than guessing at whatever arrays it
%   happens to hold.
%
%   Python twin: evie.curve_io.read_curves_mat.  Offsets on disk are 0-based on
%   both languages; the +1 below is the MATLAB indexing adjustment.
%
%   Only the variables the packed format defines are loaded, and only when
%   each has the type the format gives it.  A .mat file can hold more than
%   arrays: MATLAB stores serializable Java objects in it and deserializes
%   them on load, and an object of a class on the path runs that class's
%   loadobj.  So the variables are listed from the file's header first
%   (whos -file reads names and types; nothing is loaded), and a file whose
%   format variables are of any other type is refused before anything is read
%   (2026-11-18).  The contents of the LABELS cell cannot be typed before they
%   are loaded: open .mat files only from people you trust.
%
%   META is no longer read and is always an empty struct: a struct can carry
%   any of the above, and nothing used it.  The Python twin never read it.
%
%   See also: write_curves_mat, read_curve_csv, split_by_closure
%
%---------------------------------------------------------------------------
%   Authored: Claude Code

if exist(fpath, 'file') ~= 2
    error('READ_CURVES_MAT:notFound', 'File not found: %s', fpath);
end

% name -> the classes the packed format allows for it
numeric = {'double', 'single', 'int8', 'int16', 'int32', 'int64', ...
           'uint8', 'uint16', 'uint32', 'uint64'};
allowed = struct('format',  {{'char', 'string'}}, ...
                 'xy',      {{'double', 'single'}}, ...
                 'offsets', {numeric}, ...
                 'closed',  {[{'logical'}, numeric]}, ...
                 'labels',  {{'cell', 'char', 'string'}});
info = whos('-file', fpath);              % names and classes; nothing loaded
in_file = {info.name};
wanted = fieldnames(allowed);
to_load = {};
for k = 1:numel(wanted)
    i = find(strcmp(in_file, wanted{k}), 1);
    if isempty(i), continue; end
    if ~any(strcmp(info(i).class, allowed.(wanted{k})))
        error('READ_CURVES_MAT:unexpectedType', ...
            ['%s: variable ''%s'' is of class %s, which the packed format ' ...
             'does not store there (expected %s). Nothing was loaded.'], ...
            fpath, wanted{k}, info(i).class, strjoin(allowed.(wanted{k}), ' or '));
    end
    to_load{end+1} = wanted{k}; %#ok<AGROW>
end
if isempty(to_load)
    S = struct();
else
    S = load(fpath, to_load{:});
end

if ~isfield(S, 'format') || ~ischar(S.format) || ...
        isempty(strfind(S.format, 'evie-curves'))  %#ok<STREMP> Octave-safe
    error('READ_CURVES_MAT:notAnEnsemble', ...
        ['%s: not an evie curve ensemble (expected a ''format'' field ' ...
         'reading ''evie-curves-1'', found fields: %s). A .mat is a generic ' ...
         'container -- this one holds something else.'], ...
        fpath, strjoin(in_file(:)', ', '));
end

req = {'xy', 'offsets', 'closed'};
for k = 1:numel(req)
    if ~isfield(S, req{k})
        error('READ_CURVES_MAT:missingField', ...
            '%s: packed ensemble missing field ''%s''.', fpath, req{k});
    end
end

offsets = S.offsets(:);
N = numel(offsets) - 1;
closed = logical(S.closed(:));
if numel(closed) ~= N
    error('READ_CURVES_MAT:closedLength', ...
        '%s: %d closure flags for %d curves.', fpath, numel(closed), N);
end

curves = cell(1, N);
for i = 1:N
    curves{i} = S.xy(offsets(i)+1 : offsets(i+1), :);
end

if isfield(S, 'labels')
    labels = S.labels(:);
    if ischar(labels), labels = {labels}; end
else
    labels = repmat({'curves'}, N, 1);
end

meta = struct();                          % not read: see the help text

% Degenerate curves are legitimate in the file and fatal downstream, so say so
% on the way in rather than letting SRQD fail hundreds of curves later.  Real
% data produces them: a grain-boundary segment between two adjacent triple
% points can be a single scan step.  A cubic spline needs at least 3 points.
short = find(cellfun(@(c) size(c,1) < 3, curves));
if ~isempty(short)
    warning('READ_CURVES_MAT:degenerate', ...
        ['%s: %d of %d curves have fewer than 3 points (first few: %s) and ' ...
         'cannot be reparameterized. Filter them before SRQD.'], ...
        fpath, numel(short), N, mat2str(short(1:min(8,numel(short)))));
end

end
