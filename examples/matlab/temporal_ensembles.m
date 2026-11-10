function [X1, X2, names, img_info] = temporal_ensembles(S)
%TEMPORAL_ENSEMBLES  The two ensembles a two-sample test compares.
%
%   [X1, X2, NAMES] = TEMPORAL_ENSEMBLES(S) segments data/sun_temporal and
%   splits it by subdirectory label, preserving order within each ensemble --
%   which is what lets a witness value later be traced back to the shape that
%   produced it.
%
%   Memoised for the session, like the rest of shared_setup: the mmdG2Image
%   examples all need the same two ensembles and segmenting once is the whole
%   point of running them in one session.
%
%   Errors if the directory does not yield exactly two groups.  A two-sample
%   test compares two; taking the first two of three silently answers a
%   question nobody asked.

    global EVIE_EXAMPLE_CACHE
    if isempty(EVIE_EXAMPLE_CACHE), EVIE_EXAMPLE_CACHE = struct(); end

    if ~isfield(EVIE_EXAMPLE_CACHE, 'temporal')
        p = temporal_params(S);
        [bnd, labels, info] = import_and_segment(S.sun_temporal_dir, p);
        names = unique(labels);
        if numel(names) ~= 2
            error('temporal_ensembles:twoGroups', ...
                  'expected exactly two ensembles, found %d', numel(names));
        end
        EVIE_EXAMPLE_CACHE.temporal = struct( ...
            'X1', {bnd(strcmp(labels, names{1}))}, ...
            'X2', {bnd(strcmp(labels, names{2}))}, ...
            'names', {names}, 'img_info', {info});
    end

    X1    = EVIE_EXAMPLE_CACHE.temporal.X1;
    X2    = EVIE_EXAMPLE_CACHE.temporal.X2;
    names = EVIE_EXAMPLE_CACHE.temporal.names;
    img_info = EVIE_EXAMPLE_CACHE.temporal.img_info;
end
