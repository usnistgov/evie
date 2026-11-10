function [Cij, dists, adjacency] = knn_minimin(Curves, k, varargin)
%KNN_MINIMIN  Find k-nearest neighboring curves via minimin distance.
%
%   [CIJ, DISTS, ADJACENCY] = KNN_MINIMIN(CURVES, K) finds the K nearest
%   neighbors for each curve using the default 'exhaustive' strategy with
%   'hull' distance method.
%
%   [CIJ, DISTS, ADJACENCY] = KNN_MINIMIN(CURVES, K, METHOD) uses the
%   legacy calling convention where METHOD is passed directly to
%   minimin_dist (backward-compatible).
%
%   Name-value options:
%     'Strategy'   - KNN search strategy (default 'exhaustive'):
%                      'exhaustive' — O(N^2) pairwise via minimin_dist
%                      'direct'     — O(N^2) pairwise via pdist2
%                      'centers'    — centroid pre-filter via knnsearch,
%                                     then pdist2 for actual distances
%     'DistMethod' - Distance algorithm for 'exhaustive' strategy
%                    (default 'hull'): 'brute', 'hull', 'gabriel'.
%                    Ignored for other strategies.
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   Inputs:
%     Curves - n_re x 2 x N array of planar curves.
%     k      - Number of nearest neighbors to find.
%
%   Outputs:
%     Cij       - N x k x 4 array of nearest landmark coordinates.
%                 Cij(i,j,:) = [Ci_x, Ci_y, Cj_x, Cj_y] for the j-th
%                 neighbor of curve i.
%     dists     - N x k matrix of minimin distances.
%     adjacency - N x k matrix of neighbor indices.
%
%   See also:
%     minimin_dist, demo_spacing
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('Strategy', 'exhaustive', 'DistMethod', 'hull', 'IsOctave', []);

% Legacy calling convention: knn_minimin(Curves, k, method_string)
if numel(varargin) == 1 && ischar(varargin{1}) && ...
        ~isfield(opts, varargin{1})
    % Single string arg that isn't a recognized option name — treat as
    % dist_method for backward compatibility
    opts.DistMethod = varargin{1};
elseif numel(varargin) >= 1
    idx = 1;
    while idx <= numel(varargin)
        if ischar(varargin{idx}) && isfield(opts, varargin{idx})
            opts.(varargin{idx}) = varargin{idx+1};
            idx = idx + 2;
        else
            idx = idx + 1;
        end
    end
end
if isempty(opts.IsOctave)
    opts.IsOctave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
end

%% ---- Input validation ---------------------------------------------------
N = size(Curves, 3);
if k >= N
    error('KNN_MINIMIN:badK', ...
        'k=%d must be less than number of curves N=%d.', k, N);
end

%% ---- Dispatch -----------------------------------------------------------
strategy = lower(opts.Strategy);
switch strategy
    case 'exhaustive'
        [Cij, dists, adjacency] = knn_exhaustive(Curves, k, N, opts.DistMethod);
    case 'direct'
        [Cij, dists, adjacency] = knn_direct(Curves, k, N, opts.IsOctave);
    case 'centers'
        [Cij, dists, adjacency] = knn_centers(Curves, k, N, opts.IsOctave);
    otherwise
        error('KNN_MINIMIN:badStrategy', ...
            'Unknown strategy ''%s''. Use ''exhaustive'', ''direct'', or ''centers''.', ...
            strategy);
end

end


%% =========================================================================
%  Strategy: exhaustive — O(N^2) pairwise via minimin_dist
% ==========================================================================
function [Cij, dists, adjacency] = knn_exhaustive(Curves, k, N, dist_method)

D = zeros(N, N);
C = zeros(N, N, 4);
for i = 1:N-1
    Si = squeeze(Curves(:,:,i));
    parfor j = i+1:N
        Sj = squeeze(Curves(:,:,j));
        [dist_min, Ci_j, Cj_i] = minimin_dist(Si, Sj, dist_method);
        C(i,j,:) = [Ci_j, Cj_i];
        D(i,j) = dist_min;
    end
end
D = D + D';

% sort to find top k
dists = zeros(N, k);
Cij = zeros(N, k, 4);
adjacency = zeros(N, k);
for i = 1:N
    [~, idx_ascend] = sort(D(i,:), 'ascend');
    C(:,i,:) = C(i,:,:);  % symmetrize
    adjacency(i,:) = idx_ascend(2:k+1);
    dists(i,:) = D(i, idx_ascend(2:k+1));
    Cij(i,:,:) = C(i, idx_ascend(2:k+1), :);
end

end


%% =========================================================================
%  Strategy: direct — O(N^2) pairwise via pdist2 (no minimin_dist)
% ==========================================================================
function [Cij, dists, adjacency] = knn_direct(Curves, k, N, is_octave)

n = size(Curves, 1);
Idx_Curve = cumsum(ones(n, 1, N), 3);
Idx_ldmk = cumsum(ones(n, 1, N), 1);

dists = zeros(N, k);
Cij = zeros(N, k, 4);
I = eye(N);
adjacency = zeros(N, k);

% Select pdist2 metric: fasteuclidean is MATLAB-only
if is_octave
    pdist_metric = 'euclidean';
else
    pdist_metric = 'fasteuclidean';
end

parfor i = 1:N
    not_i = logical(ones(N,1) - I(:,i));
    N_rem = n * (N - 1);

    Curves_j = [reshape(Curves(:,1,not_i), N_rem, 1), ...
                reshape(Curves(:,2,not_i), N_rem, 1)];
    idx_curves_j = reshape(Idx_Curve(:,1,not_i), N_rem, 1);
    idx_ldmk_j = reshape(Idx_ldmk(:,1,not_i), N_rem, 1);

    dists_j = zeros(1, k);
    Cvec = zeros(k, 4);
    target_nodes = zeros(1, k);
    Curves_cmp = Curves_j;
    idx_curve_cmp = idx_curves_j;
    idx_ldmk_cmp = idx_ldmk_j;

    for j = 1:k
        [D, idx_small_i] = pdist2(squeeze(Curves(:,:,i)), Curves_cmp, ...
                                  pdist_metric, 'Smallest', 1);
        [dists_j(j), idx_small] = min(D);

        target_nodes(j) = idx_curve_cmp(idx_small);
        idx_small_j = idx_ldmk_cmp(idx_small);

        Ci_j = squeeze(Curves(idx_small_i(idx_small), :, i));
        Cj_i = squeeze(Curves(idx_small_j, :, target_nodes(j)));
        Cvec(j,:) = [Ci_j(:)', Cj_i(:)'];

        idx_keep = (idx_curve_cmp ~= target_nodes(j));
        Curves_cmp = Curves_cmp(idx_keep,:);
        idx_curve_cmp = idx_curve_cmp(idx_keep);
        idx_ldmk_cmp = idx_ldmk_cmp(idx_keep);
    end

    adjacency(i,:) = target_nodes;
    dists(i,:) = dists_j;
    Cij(i,:,:) = Cvec;
end

end


%% =========================================================================
%  Strategy: centers — centroid pre-filter via knnsearch
% ==========================================================================
function [Cij, dists, adjacency] = knn_centers(Curves, k, N, is_octave)

% Compute curve centroids
C0 = squeeze(mean(Curves, 1))';

% Find k+1 nearest centroids (including self)
if is_octave
    % Octave: knnsearch requires statistics package
    Idx = knnsearch(C0, C0, 'K', k+1);
else
    Idx = knnsearch(C0, C0, 'K', k+1);
end

% Discard self-match (first column)
Idx = Idx(:, 2:end);

% Select pdist2 metric
if is_octave
    pdist_metric = 'euclidean';
else
    pdist_metric = 'fasteuclidean';
end

% Compute actual minimin distances for centroid neighbors
dists = zeros(N, k);
Cij = zeros(N, k, 4);
adjacency = zeros(N, k);

parfor i = 1:N
    target_nodes = Idx(i,:)';
    dists_j = zeros(1, k);
    Cvec = zeros(k, 4);

    for j = 1:k
        [dsmall, idx_small_i] = pdist2(Curves(:,:,i), ...
            Curves(:,:,target_nodes(j)), pdist_metric, 'Smallest', 1);
        [dists_j(j), idx_small_j] = min(dsmall);

        Ci_j = squeeze(Curves(idx_small_i(idx_small_j), :, i));
        Cj_i = squeeze(Curves(idx_small_j, :, target_nodes(j)));
        Cvec(j,:) = [Ci_j(:)', Cj_i(:)'];
    end

    adjacency(i,:) = target_nodes;
    dists(i,:) = dists_j;
    Cij(i,:,:) = Cvec;
end

end
