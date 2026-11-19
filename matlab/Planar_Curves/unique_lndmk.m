function [P, n_out, n_removed] = unique_lndmk(P0, method, tol)
%UNIQUE_LNDMK  Remove duplicate landmarks from an ordered point set.
%
%   [P, N, N_REMOVED] = UNIQUE_LNDMK(P0) removes consecutive arc-length
%   near-duplicates using a relative tolerance of 1e-7.  This is the
%   appropriate default for 1-D submanifolds (curves) — the primary use
%   case in this codebase — and runs in O(M) time and memory.
%
%   [P, N, N_REMOVED] = UNIQUE_LNDMK(P0, METHOD) selects the
%   deduplication strategy:
%     'arc' (default) — O(M) consecutive arc-length filtering; removes
%       any point whose normalized inter-point distance to its predecessor
%       is at or below a relative tolerance TOL (default 1e-7).
%     'pairwise' — all-pairs duplicate removal under an absolute Euclidean
%       distance tolerance TOL (default 1e-10).  First occurrence kept.
%       O(M*K) time, O(M*D) memory (where K = unique count, D = ambient
%       dimension).  Use this only when non-consecutive duplicates must be
%       caught — for ordinary curve data, prefer the 'arc' default.
%
%   [P, N, N_REMOVED] = UNIQUE_LNDMK(P0, METHOD, TOL) overrides the
%   tolerance.  For 'arc', TOL is a relative threshold (default 1e-7).
%   For 'pairwise', TOL is an absolute distance (default 1e-10).
%
%   Inputs:
%     P0     - M-by-D matrix of ordered landmarks.
%     method - 'arc' (default) or 'pairwise'.
%     tol    - Tolerance scalar (optional; defaults per method as above).
%
%   Outputs:
%     P         - N-by-D matrix of retained landmarks (N <= M).
%     n_out     - Number of unique landmarks retained.
%     n_removed - Number of landmarks removed.
%
%   Notes:
%     - 'pairwise' was the default through v1.1.0 but was changed to 'arc'
%       in v1.1.1: pairwise's previous squareform-based implementation cost
%       O(M^2) memory and OOMed on smaller machines for large landmark
%       sets.  The current 'pairwise' implementation streams without
%       materializing the full distance matrix, but 'arc' remains a better
%       fit for curves regardless.
%     - 'arc' only removes consecutive near-duplicates.  Non-consecutive
%       coincident points (e.g. the closing point of a closed curve) are
%       preserved.  Callers that close curves explicitly (SRQD) should
%       guard their close-append step with a distance check to avoid
%       double-appending; see SRQD.m for the pattern.
%     - The first point is always retained by both methods.
%
%   Example:
%     P0 = [0 0; 1e-12 0; 1 0; 2 0; 0 0];
%     [P, n, nrm] = unique_lndmk(P0);                  % arc (default)
%     [P, n, nrm] = unique_lndmk(P0, 'pairwise');      % all-pairs
%     [P, n, nrm] = unique_lndmk(P0, 'arc', 1e-6);     % custom arc tol
%
%   See also:
%     planar_reparam, SRQD
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Defaults -----------------------------------------------------------
if nargin < 2 || isempty(method)
    method = 'arc';
end

%% ---- Dispatch -----------------------------------------------------------
switch lower(method)
    case 'arc'
        if nargin < 3 || isempty(tol)
            tol = 1e-7;
        end
        [P, n_out, n_removed] = arc_dedup(P0, tol);

    case 'pairwise'
        if nargin < 3 || isempty(tol)
            tol = 1e-10;
        end
        [P, n_out, n_removed] = pairwise_dedup(P0, tol);

    otherwise
        error('UNIQUE_LNDMK:badMethod', ...
              'Unknown method ''%s''. Use ''arc'' or ''pairwise''.', method);
end

end

%% ========================================================================
%  LOCAL FUNCTIONS
%  ========================================================================

function [P, n_out, n_removed] = arc_dedup(P0, tol)
%ARC_DEDUP  Remove consecutive arc-length duplicates (O(M) time and memory).
    if size(P0, 1) <= 1
        P = P0; n_out = size(P0, 1); n_removed = 0;
        return
    end
    dt0 = sqrt(sum(diff(P0, 1).^2, 2));
    dt  = dt0 / max(dt0);
    ind = [false; dt <= tol];
    P = P0(~ind,:);
    n_out = size(P, 1);
    n_removed = sum(ind);
end

function [P, n_out, n_removed] = pairwise_dedup(P0, tol)
%PAIRWISE_DEDUP  Remove all-pairs duplicates without forming the full
%   distance matrix.  Streams candidates against the kept set, costing
%   O(M*D) memory (vs O(M^2) for the previous squareform-based impl).
%   Time is O(M*K) where K is the number of retained points.
    n0 = size(P0, 1);
    if n0 <= 1
        P = P0; n_out = n0; n_removed = 0;
        return
    end

    % Pre-allocate kept-points buffer at worst-case size.  Cheaper than
    % growing dynamically inside the loop.
    P_kept = zeros(n0, size(P0, 2));
    P_kept(1, :) = P0(1, :);
    n_kept = 1;

    keep = false(n0, 1);
    keep(1) = true;

    for i = 2:n0
        % Distance from P0(i,:) to all previously kept points.  This is a
        % single n_kept-row vector — never a full n0-by-n0 matrix.
        d = vecnorm(P_kept(1:n_kept, :) - P0(i, :), 2, 2);
        if min(d) > tol
            n_kept = n_kept + 1;
            P_kept(n_kept, :) = P0(i, :);
            keep(i) = true;
        end
    end

    P = P0(keep, :);
    n_out = n_kept;
    n_removed = n0 - n_out;
end
