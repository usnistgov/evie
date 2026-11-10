function [d_min, p1, p2, idx1, idx2] = minimin_dist(S1, S2, method)
% MINIMIN_DIST Compute minimum distance between two finite planar point sets.
%
%   [d_min, p1, p2, idx1, idx2] = minimin_dist(S1, S2)
%   [d_min, p1, p2, idx1, idx2] = minimin_dist(S1, S2, method)
%
%   Computes the minimum Euclidean distance between any point in S1 and
%   any point in S2. Based on algorithms from:
%   Toussaint & Bhattacharya, "Optimal algorithms for computing the minimum
%   distance between two finite planar sets," Pattern Recognition Letters, 1983.
%
% INPUTS:
%   S1     - First point set, n1 x 2 matrix (each row is [x, y])
%   S2     - Second point set, n2 x 2 matrix (each row is [x, y])
%   method - (optional) Algorithm to use:
%            'brute'   - Brute force O(n1*n2), vectorized (default)
%            'hull'    - Convex hull boundary (vertices + edge points)
%            'gabriel' - Gabriel graph based, works for non-convex sets
%
% OUTPUTS:
%   d_min  - Minimum distance between the two sets
%   p1     - Point in S1 achieving minimum distance (1 x 2)
%   p2     - Point in S2 achieving minimum distance (1 x 2)
%   idx1   - Index of p1 in S1
%   idx2   - Index of p2 in S2
%
% ALGORITHM:
%   The brute-force method computes all pairwise distances using vectorized
%   operations. The hull method exploits the fact that minimum distance
%   is achieved by points on the convex hull boundaries, including both
%   hull vertices and any points lying on hull edges.
%
%   The gabriel method works for arbitrary (non-convex) point sets:
%   1. Compute Voronoi diagram of S1 ∪ S2
%   2. Extract Gabriel graph (dual subgraph of Voronoi/Delaunay)
%   3. Filter edges connecting points from distinct sets
%   4. Return minimum distance among cross-set Gabriel edges
%
% EXAMPLE:
%   S1 = randn(100, 2);
%   S2 = randn(50, 2) + 5;
%   [d, p1, p2] = minimin_dist(S1, S2);
%
% See also: convhull, delaunay, voronoi

    % Input validation
    if nargin < 2
        error('minimin_dist:invalidInput', 'Two point sets required');
    end
    if nargin < 3
        method = 'brute';
    end

    % Validate point sets
    if isempty(S1) || isempty(S2)
        error('minimin_dist:emptySet', 'Point sets cannot be empty');
    end
    if size(S1, 2) ~= 2 || size(S2, 2) ~= 2
        error('minimin_dist:invalidDimension', 'Point sets must be n x 2 matrices');
    end

    switch lower(method)
        case 'brute'
            [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        case 'hull'
            [d_min, p1, p2, idx1, idx2] = minimin_hull(S1, S2);
        case 'gabriel'
            [d_min, p1, p2, idx1, idx2] = minimin_gabriel(S1, S2);
        otherwise
            error('minimin_dist:invalidMethod', 'Unknown method: %s', method);
    end
end

function [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2)
% Brute-force vectorized computation of minimum distance
% Complexity: O(n1 * n2) but efficient due to vectorization

    n1 = size(S1, 1);
    n2 = size(S2, 1);

    % Compute squared distances using vectorized operations
    % ||p1 - p2||^2 = ||p1||^2 + ||p2||^2 - 2*p1*p2'
    sq_norm1 = sum(S1.^2, 2);  % n1 x 1
    sq_norm2 = sum(S2.^2, 2);  % n2 x 1

    % Distance matrix: D(i,j) = ||S1(i,:) - S2(j,:)||^2
    D_sq = bsxfun(@plus, sq_norm1, sq_norm2') - 2 * (S1 * S2');

    % Handle numerical issues (small negative values)
    D_sq = max(D_sq, 0);

    % Find minimum
    [min_per_row, min_col_idx] = min(D_sq, [], 2);
    [d_sq_min, idx1] = min(min_per_row);
    idx2 = min_col_idx(idx1);

    d_min = sqrt(d_sq_min);
    p1 = S1(idx1, :);
    p2 = S2(idx2, :);
end

function [d_min, p1, p2, idx1, idx2] = minimin_hull(S1, S2)
% Convex hull based algorithm
% The minimum distance between two sets is achieved by points on
% their convex hulls (Toussaint & Bhattacharya, 1983)
%
% This implementation includes not just hull vertices but also any points
% that lie on hull edges, ensuring correctness when interior points of the
% original set fall exactly on the convex hull boundary.
%
% Complexity: O((n1+n2)*log(n1+n2)) for hull computation + O(h1*h2) for search
% where h1, h2 are hull sizes (typically much smaller than n1, n2)

    n1 = size(S1, 1);
    n2 = size(S2, 1);

    % Handle small sets directly
    if n1 <= 3 || n2 <= 3
        [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        return;
    end

    % Compute convex hulls
    try
        hull1_idx = convhull(S1(:,1), S1(:,2));
        hull2_idx = convhull(S2(:,1), S2(:,2));
    catch
        % Fall back to brute force if convhull fails (e.g., collinear points)
        [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        return;
    end

    % Get all points on hull boundary (vertices + points on edges)
    boundary1_idx = points_on_hull_boundary(S1, hull1_idx);
    boundary2_idx = points_on_hull_boundary(S2, hull2_idx);

    % Get boundary points
    B1 = S1(boundary1_idx, :);
    B2 = S2(boundary2_idx, :);

    % Find minimum distance between boundary points
    [d_min, ~, ~, b_idx1, b_idx2] = minimin_brute(B1, B2);

    % Map back to original indices
    idx1 = boundary1_idx(b_idx1);
    idx2 = boundary2_idx(b_idx2);
    p1 = S1(idx1, :);
    p2 = S2(idx2, :);
end

function boundary_idx = points_on_hull_boundary(S, hull_idx)
% Find all points from S that lie on the convex hull boundary
% (either as vertices or on edges between vertices)
%
% Inputs:
%   S        - n x 2 point set
%   hull_idx - Indices of convex hull vertices (from convhull, includes wrap)
%
% Output:
%   boundary_idx - Indices of all points lying on hull boundary

    n = size(S, 1);
    n_hull = length(hull_idx) - 1;  % Last index wraps to first

    on_boundary = false(n, 1);

    % Mark hull vertices as on boundary
    on_boundary(hull_idx(1:n_hull)) = true;

    % Check each non-vertex point against each hull edge
    tol = 1e-12;
    for i = 1:n
        if on_boundary(i)
            continue;  % Already marked as hull vertex
        end

        P = S(i, :);

        % Check against each edge of the hull
        for e = 1:n_hull
            A = S(hull_idx(e), :);
            B = S(hull_idx(e+1), :);

            if point_on_segment(P, A, B, tol)
                on_boundary(i) = true;
                break;
            end
        end
    end

    boundary_idx = find(on_boundary);
end

function on_seg = point_on_segment(P, A, B, tol)
% Check if point P lies on the line segment from A to B
%
% Method:
%   1. Check collinearity via cross product
%   2. Check if P is between A and B via parameter t

    AB = B - A;
    AP = P - A;

    % Cross product (2D): AB x AP = AB(1)*AP(2) - AB(2)*AP(1)
    cross = AB(1) * AP(2) - AB(2) * AP(1);

    % Check collinearity
    len_AB = sqrt(sum(AB.^2));
    if len_AB < tol
        % A and B are the same point
        on_seg = sqrt(sum(AP.^2)) < tol;
        return;
    end

    if abs(cross) > tol * len_AB
        % Not collinear
        on_seg = false;
        return;
    end

    % Compute parameter t where P = A + t * AB
    % Use the dimension with larger extent to avoid division issues
    if abs(AB(1)) > abs(AB(2))
        t = AP(1) / AB(1);
    else
        t = AP(2) / AB(2);
    end

    % P is on segment if t in [0, 1]
    on_seg = (t >= -tol) && (t <= 1 + tol);
end

function [d_min, p1, p2, idx1, idx2] = minimin_gabriel(S1, S2)
% Gabriel graph based algorithm for minimum distance
% Works correctly for non-convex point configurations.
%
% Algorithm:
%   1. Compute Voronoi diagram of S = S1 ∪ S2 (via Delaunay triangulation)
%   2. Extract Gabriel graph as subgraph of Delaunay triangulation
%   3. Filter edges to those connecting S1 to S2
%   4. Return minimum distance among cross-set edges
%
% The Gabriel graph contains edge (i,j) iff the circle with diameter
% from point i to point j contains no other points from S.
%
% Complexity: O((n1+n2)*log(n1+n2)) for Delaunay + O(E) for Gabriel extraction
% where E is the number of Delaunay edges

    n1 = size(S1, 1);
    n2 = size(S2, 1);

    % Handle small sets directly with brute force
    if n1 + n2 <= 4
        [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        return;
    end

    % Step 1: Combine point sets
    % S1 points have indices 1:n1, S2 points have indices (n1+1):(n1+n2)
    S = [S1; S2];
    n = n1 + n2;

    % Step 2: Compute Delaunay triangulation (dual of Voronoi diagram)
    try
        tri = delaunay(S(:,1), S(:,2));
    catch
        % Fall back to brute force if Delaunay fails
        [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        return;
    end

    % Extract unique edges from triangulation
    edges = [tri(:,[1,2]); tri(:,[2,3]); tri(:,[3,1])];
    edges = sort(edges, 2);  % Ensure i < j for each edge
    edges = unique(edges, 'rows');

    % Step 3: Filter to Gabriel graph edges
    % Edge (i,j) is in Gabriel graph iff no point k lies inside the circle
    % with diameter from S(i) to S(j)
    gabriel_mask = true(size(edges, 1), 1);

    for e = 1:size(edges, 1)
        i = edges(e, 1);
        j = edges(e, 2);

        % Circle center is midpoint, radius is half the distance
        center = (S(i,:) + S(j,:)) / 2;
        radius_sq = sum((S(i,:) - S(j,:)).^2) / 4;

        % Check if any other point lies strictly inside the circle
        for k = 1:n
            if k == i || k == j
                continue;
            end
            dist_sq = sum((S(k,:) - center).^2);
            if dist_sq < radius_sq - 1e-12  % Tolerance for numerical stability
                gabriel_mask(e) = false;
                break;
            end
        end
    end

    gabriel_edges = edges(gabriel_mask, :);

    % Step 4: Filter to cross-set edges (one endpoint in S1, other in S2)
    % S1 indices: 1 to n1, S2 indices: n1+1 to n1+n2
    in_S1 = gabriel_edges <= n1;
    in_S2 = gabriel_edges > n1;
    cross_set_mask = (in_S1(:,1) & in_S2(:,2)) | (in_S2(:,1) & in_S1(:,2));
    cross_edges = gabriel_edges(cross_set_mask, :);

    % Step 5: Compute distances for cross-set edges
    if isempty(cross_edges)
        % No cross-set Gabriel edges found; fall back to brute force
        % This can happen in degenerate cases
        [d_min, p1, p2, idx1, idx2] = minimin_brute(S1, S2);
        return;
    end

    dists = sqrt(sum((S(cross_edges(:,1),:) - S(cross_edges(:,2),:)).^2, 2));

    % Step 6: Find minimum
    [d_min, min_idx] = min(dists);
    i_global = cross_edges(min_idx, 1);
    j_global = cross_edges(min_idx, 2);

    % Map back to original set indices
    if i_global <= n1
        idx1 = i_global;
        idx2 = j_global - n1;
    else
        idx1 = j_global;
        idx2 = i_global - n1;
    end

    p1 = S1(idx1, :);
    p2 = S2(idx2, :);
end
