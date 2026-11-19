function [bool,Xint,ind,tp,tq] = selfintersect(X,tol,econ)
%SELFINTERSECT  Detect self-intersections in a discrete planar curve.
%
%   [BOOL, XINT, IND, TP, TQ] = SELFINTERSECT(X, TOL, ECON) checks the
%   discrete planar curve X for self-intersections by solving the linear
%   system for every pair of non-adjacent segments.  An intersection is
%   flagged when both local parameters lie strictly within (TOL, 1-TOL).
%   A rank-deficiency check on the centered data matrix is also performed.
%
%   Inputs:
%     X     - n-by-2 discrete planar curve.  For closed curves the last
%             point must duplicate the first (closure condition
%             X(1,:) = X(n,:)).
%     tol   - Tolerance parameter; an intersection is reported only if
%             both local parameters t satisfy tol < t < 1-tol.
%     econ  - String controlling early exit.  Set to 'fast' to return
%             after the first intersection is found; any other value
%             performs an exhaustive search over all segment pairs.
%
%   Outputs:
%     bool  - Logical scalar; true if a self-intersection or a
%             rank-deficient (collinear) configuration is detected.
%     Xint  - K-by-2 matrix of intersection point coordinates (K = 0 if
%             none found).
%     ind   - n-by-n logical matrix; ind(p,q) is true when segments p
%             and q intersect.
%     tp    - n-by-1 vector of local parameters on the first segment;
%             tp(p) is non-zero only when segment p participates in an
%             intersection.
%     tq    - n-by-1 vector of local parameters on the second segment;
%             tq(q) is non-zero only when segment q participates in an
%             intersection.
%
%   Notes:
%     - Intersection coordinates are computed as the affine combination
%       Xint(p,:) = tp(p)*X(p+1,:) + (1-tp(p))*X(p,:).
%     - A collinear (rank-deficient) curve is also flagged as
%       self-intersecting: if the smallest eigenvalue of the centered
%       Gram matrix X_cen'*X_cen is <= 1e-6, bool is set to true.
%
%   Example:
%     X = [0 0; 1 1; 1 0; 0 1; 0 0];
%     [has_cross, pts] = selfintersect(X, 1e-10, 'full');
%
%   See also:
%     unique_lndmk
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

bool = false;

% infer number of landmarks
n = size(X,1);
nSegs = n - 1;

% segment differences (2 x nSegs)
diffX = diff(X)';

% Pre-compute bounding boxes for all segments [xmin, xmax, ymin, ymax]
X1 = X(1:end-1,:);  % segment start points
X2 = X(2:end,:);    % segment end points
seg_xmin = min(X1(:,1), X2(:,1));
seg_xmax = max(X1(:,1), X2(:,1));
seg_ymin = min(X1(:,2), X2(:,2));
seg_ymax = max(X1(:,2), X2(:,2));

% Preallocate output
ind = false(n,n);
tp = zeros(n,1);
tq = zeros(n,1);
Xint = zeros(n,2);

fast_mode = strcmpi(econ,'fast');

% Process segments - vectorize inner loop for efficiency
for p = 1:nSegs-1
    % Candidate segments: q > p (skip adjacent segment q = p+1 implicitly
    % through tolerance, but we can explicitly start at p+2 for clarity)
    q_start = p + 2;  % skip adjacent segment
    if q_start > nSegs
        continue
    end
    q_range = q_start:nSegs;
    nCand = length(q_range);

    % Bounding box pre-filter: check for overlap
    % Boxes overlap if: NOT (p.xmax < q.xmin OR p.xmin > q.xmax OR ...)
    % Note: this criteria can be strengthened by aligning bounding rectangles with
    % the line segments
    bb_overlap = ~(seg_xmax(p) < seg_xmin(q_range) | ...
                   seg_xmin(p) > seg_xmax(q_range) | ...
                   seg_ymax(p) < seg_ymin(q_range) | ...
                   seg_ymin(p) > seg_ymax(q_range));

    if ~any(bb_overlap)
        continue
    end

    % Only test segments with overlapping bounding boxes
    q_test = q_range(bb_overlap);
    nTest = length(q_test);

    % Vectorized intersection test for all candidate q
    % System: [dp, -dq] * [t1; t2] = X(q,:) - X(p,:)
    % where dp = diffX(:,p), dq = diffX(:,q)

    dp = diffX(:,p);  % 2x1
    dq = diffX(:,q_test);  % 2 x nTest

    % Right-hand side: X(q,:) - X(p,:) for each q
    b1 = X(q_test,1) - X(p,1);  % nTest x 1
    b2 = X(q_test,2) - X(p,2);  % nTest x 1

    % Determinant of A = [dp, -dq]:
    % det(A) = dp(1)*(-dq(2,:)) - (-dq(1,:))*dp(2) = -dp(1)*dq(2,:) + dp(2)*dq(1,:)
    det_A = dp(2)*dq(1,:) - dp(1)*dq(2,:);  % 1 x nTest

    % Skip near-parallel segments (det ~ 0)
    valid = abs(det_A) > 1e-14;
    if ~any(valid)
        continue
    end

    % Solve 2x2 system using Cramer's rule (vectorized)
    % t1 = (A22*b1 - A12*b2) / det  where A = [dp, -dq]
    % A11 = dp(1), A21 = dp(2), A12 = -dq(1,:), A22 = -dq(2,:)
    % t1 = (-dq(2,:).*b1' - (-dq(1,:)).*b2') / det = (-dq(2,:).*b1' + dq(1,:).*b2') / det
    t1 = (-dq(2,:).*b1' + dq(1,:).*b2') ./ det_A;

    % t2 = (A11*b2 - A21*b1) / det = (dp(1)*b2' - dp(2)*b1') / det
    t2 = (dp(1)*b2' - dp(2)*b1') ./ det_A;

    % Check valid intersections: both t in (tol, 1-tol)
    intersects = valid & (t1 > tol) & (t1 < 1-tol) & (t2 > tol) & (t2 < 1-tol);

    if any(intersects)
        hit_idx = find(intersects);
        for k = 1:length(hit_idx)
            qi = q_test(hit_idx(k));
            ind(p, qi) = true;
            tp(p) = t1(hit_idx(k));
            tq(qi) = t2(hit_idx(k));
            Xint(p,:) = t1(hit_idx(k))*X(p+1,:) + (1-t1(hit_idx(k)))*X(p,:);
            if fast_mode
                break
            end
        end
        if fast_mode
            break
        end
    end
end
Xint = Xint(tp ~= 0,:);

% Check if any intersection was found
if any(ind(:))
    bool = true;
end

% Also check for rank deficiency (collinear points)
% Use mean subtraction instead of ones(n,n)*X./n for efficiency
if ~bool
    Xcen = X - mean(X, 1);
    % For 2x2 Gram matrix G = Xcen'*Xcen, compute min eigenvalue analytically:
    % λ_min = (trace - sqrt(trace^2 - 4*det)) / 2
    G = Xcen' * Xcen;
    trG = G(1,1) + G(2,2);
    detG = G(1,1)*G(2,2) - G(1,2)*G(2,1);
    disc = trG*trG - 4*detG;
    if disc < 0
        disc = 0;  % numerical safety for near-zero discriminant
    end
    lambda_min = (trG - sqrt(disc)) / 2;
    if lambda_min <= 1e-6
        bool = true;
    end
end
