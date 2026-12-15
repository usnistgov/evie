function [SST, L, R] = SRQD(CRV, n_re, stype, varargin)
%SRQD  Compute Square-Root Quadrature Decomposition of a shape ensemble.
%
%   [SST, L, R] = SRQD(CRV, N_RE, STYPE) processes a cell array of planar
%   curves using a default reference shape (the FIRST ensemble curve).
%
%   [SST, L, R] = SRQD(CRV, N_RE, STYPE, REF_SHP) uses the supplied
%   reference shape for Procrustes alignment (backward-compatible).
%
%   [SST, L, R] = SRQD(CRV, N_RE, STYPE, ..., 'Name', Value) accepts
%   additional name-value options.
%
%   Inputs:
%     CRV      - 1-by-N cell array; each cell contains a Ki-by-d matrix of
%                ordered landmarks describing a single curve.  d is the
%                ambient embedding dimension: 2 for planar curves (the
%                historical default), 3 for space curves.  Closed/periodic
%                shapes are supported for d=2 only.
%     n_re     - Desired number of landmarks after re-parameterization.
%     stype    - String specifying the spline type: 'periodic' (closed),
%                'natural', 'clamped', etc.
%
%   Name-value options:
%     'RefShape'     - Reference shape for Procrustes alignment.
%                      Default: the FIRST ensemble curve, reparameterized
%                      (n_re+1 points closed, n_re open) and centered;
%                      deterministic.  A straight segment would not do for
%                      open curves: reversed, it is the same segment rotated
%                      by pi, so it cannot choose a traversal.  Choose an
%                      asymmetric reference: rotational
%                      symmetry leaves a closed curve's seam to rounding, and
%                      mirror symmetry does the same to the traversal
%                      (chiral_reference has neither).
%     'QuadWeights'  - n_re-by-1 weight vector summing to 1.
%                      Default: (1/n_re)*ones(n_re,1) (uniform).  Closed
%                      curves accept only the uniform weights.
%     'QuadNodes'    - n_re-by-1 parameter values in [0,1] at which to
%                      sample the curve.
%                      Default: linspace(0,1,n_re)' for open curves and
%                      (0:n_re-1)'/n_re for closed ones (the closure point
%                      at 1 is added internally).  Closed curves accept only
%                      that default: their registration shifts the landmark
%                      rows cyclically to move the seam, which keeps each
%                      point at its own node and weight only when nodes are
%                      evenly spaced and weights equal
%                      (error SRQD:closedQuadrature).
%     'Traversal'    - 'either' (default) or 'given'.  The alignment
%                      searches cyclic shifts of the landmark rows (closed
%                      curves) and an orthogonal map of the coordinates;
%                      neither reverses the landmark order, so under 'given'
%                      a curve traced backwards is fitted as its MIRROR IMAGE
%                      traced forwards.  'either' also fits the reversed
%                      order and keeps the better fit (closed: over all
%                      cyclic shifts of both orders; open: the better of the
%                      two orientations, each with its optimal orthogonal
%                      map), so the result does not depend on the direction
%                      of traversal.  The orthogonal map includes
%                      reflections, so a curve and its mirror image then
%                      register to the same point.  The reference decides
%                      which of the two represents a curve, so it must not
%                      match its own mirror image; SRQD warns if it does.
%                      'given' reproduces earlier outputs exactly, and for
%                      open curves skips the orthogonal alignment as before.
%                      Open curves under 'either' need weights and nodes
%                      symmetric under reversal (uniform and Gauss-Legendre
%                      are); anything else is an error.
%
%   Outputs:
%     SST      - Struct with fields (d = embedding dimension):
%                  .Xre      - (n_re-by-d-by-N) reparameterized landmarks.
%                  .b        - (N-by-d) translation vectors.
%                  .Xstnd    - (n_re-by-d-by-N) standardized shapes.
%                  .P        - (d-by-d-by-N) generalized scaling matrices.
%                  .evals    - (N-by-d) eigenvalues.
%                  .clsd_cond - Logical (closed or open treatment).
%                  .reversed - (N-by-1) logical, under 'either' only: true
%                              where the reversed landmark order was kept
%                              (.Xre then lists that curve backwards).
%                  .traversal_margin - (N-by-1), under 'either' only: the
%                              relative gap between the best fits of the
%                              two traversals.  Near zero marks curves whose
%                              traversal (and so, with reflections, whether
%                              the curve or its mirror image represents it)
%                              was decided by a small margin.
%     L        - (N-by-1) arc lengths.
%     R        - (d-by-d-by-N) rotation matrices.
%
%   Notes:
%     - Backward compatibility: SRQD(CRV, n_re, stype, ref_shp) with a
%       numeric 4th argument is detected automatically and treated as the
%       reference shape.
%     - When QuadWeights are supplied, centering uses w'*X instead of
%       mean(X), the centering projector becomes (I - ones*w'), and
%       affine_trans receives the weight vector for weighted SVD.
%     - QuadNodes are passed through to planar_reparam(..., 'Nodes', nodes)
%       so the interpolant is evaluated at those arc-length-space positions.
%     - Twin of evie.planar_curves.srqd (Python).
%
%   Example:
%     curves = cell(1,30);
%     t = linspace(0,2*pi,120)';
%     for k = 1:30
%         r = 1 + 0.05*randn;
%         curves{k} = [r*cos(t)+0.02*randn(size(t)), r*sin(t)+0.02*randn(size(t))];
%     end
%     [SST, L, R] = SRQD(curves, 150, 'periodic', chiral_reference(150));
%
%   See also:
%     unique_lndmk, planar_reparam, cycl_procrustes, affine_trans, sst_approx,
%     chiral_reference
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse arguments ----------------------------------------------------
opts = struct('RefShape', [], 'QuadWeights', [], 'QuadNodes', [], ...
              'Traversal', 'either');
ref_shp_set = false;

% Backward compatibility: detect numeric 4th argument as ref_shp
k = 1;
while k <= numel(varargin)
    if k == 1 && isnumeric(varargin{k}) && ~ischar(varargin{k})
        % Legacy calling convention: SRQD(CRV, n_re, stype, ref_shp)
        opts.RefShape = varargin{k};
        ref_shp_set = true;
        k = k + 1;
    elseif ischar(varargin{k}) && isfield(opts, varargin{k})
        opts.(varargin{k}) = varargin{k+1};
        if strcmpi(varargin{k}, 'RefShape')
            ref_shp_set = true;
        end
        k = k + 2;
    else
        k = k + 1;
    end
end

if ~ischar(opts.Traversal) || ~any(strcmpi(opts.Traversal, {'either', 'given'}))
    error('SRQD:badTraversal', 'Traversal must be ''either'' or ''given''.');
end
either = strcmpi(opts.Traversal, 'either');

% number of samples
N = numel(CRV);

% ambient embedding dimension (2 for planar curves, 3 for space curves such
% as geodesic segments traced on a surface).  Inferred from the data so the
% decomposition stays dimension-generic; affine_trans, the Grassmannian
% log/exp maps, and SPD(d) are all already written for arbitrary d.
d = size(CRV{1}, 2);

% Quadrature weights (default: uniform)
if isempty(opts.QuadWeights)
    w = (1/n_re) * ones(n_re, 1);
else
    w = opts.QuadWeights(:);
end

% Quadrature nodes (default: empty = linspace inside planar_reparam)
quad_nodes = opts.QuadNodes;

%% ---- Closed vs open detection -------------------------------------------
% Closure is RAW -- a SUPPLIED reference shape whose first and last points
% coincide -- or IMPLIED by periodic spline selection.  Only a supplied
% reference counts, so closure is decided before any default is built: the
% open default below is the first curve, and a first curve that happens to
% be a closed polygon must not flip an open ensemble to closed.  This mirrors
% evie/planar_curves/srqd.py, which decides closure first for the same reason.
% The periodic test is deliberately NOT nested inside the reference-shape
% guard: a periodic spline ALWAYS means a closed curve, whether or not a
% reference happens to have been supplied.
CLSD = false;
if ref_shp_set && ~isempty(opts.RefShape) && ...
        norm(opts.RefShape(1,:) - opts.RefShape(end,:)) <= 2*eps
    CLSD = true;
end
if strcmpi(stype, 'periodic')
    CLSD = true;
end

% The closed branch aligns via cycl_procrustes, an FFT-based cyclic Procrustes
% intrinsic to the plane (2x2 rotation).  There is no drop-in cyclic alignment
% for d>2, so reject that combination rather than silently mis-rotating.
if CLSD && d ~= 2
    error('SRQD:closedPlanarOnly', ...
        ['Closed/periodic SRQD is implemented for planar curves (d=2) only; ', ...
         'got d=%d. Use an open spline type (e.g. ''variational'', ', ...
         '''not-a-knot'') for space curves.'], d);
end

% Closed curves are registered by shifting their landmark rows cyclically,
% which moves the seam along the curve only when the rows sit at evenly
% spaced nodes with equal weights: the periodic trapezoid rule, which is also
% the right quadrature for a closed curve.  Uneven nodes or weights would
% travel with the rows and end up attached to the wrong points, so refuse
% them rather than return wrong coordinates quietly.  (For now: moving the
% nodes with the rows would lift this if a study needs it.)  Mirrors
% evie/planar_curves/srqd.py.
if CLSD
    if ~isempty(quad_nodes) && (numel(quad_nodes) ~= n_re || ...
            max(abs(quad_nodes(:) - (0:n_re-1)'/n_re)) > 1e-12)
        error('SRQD:closedQuadrature', ...
            ['Closed curves need evenly spaced quadrature nodes ', ...
             '((0:n_re-1)''/n_re, the default; omit ''QuadNodes''): ', ...
             'registration moves the seam by shifting the landmark rows ', ...
             'cyclically, which keeps each point at its own node only when ', ...
             'the nodes are evenly spaced.']);
    end
    if ~isempty(opts.QuadWeights) && (numel(w) ~= n_re || max(abs(w - 1/n_re)) > 1e-12)
        error('SRQD:closedQuadrature', ...
            ['Closed curves need uniform quadrature weights (1/n_re each, ', ...
             'the default; omit ''QuadWeights''): registration moves the seam ', ...
             'by shifting the landmark rows cyclically, which keeps each ', ...
             'weight on its own point only when the weights are equal.']);
    end
end

%% ---- Default reference shape --------------------------------------------
if ~ref_shp_set
    if strcmpi(stype, 'periodic')
        % FIRST curve of the ensemble, centered & reparameterized.  This is
        % deterministic -- earlier wording called it a "random curve from
        % ensemble", which it has never been, and which wrongly implied runs
        % were not reproducible.
        rnd_crv = CRV{1};
        [Xref, ~] = planar_reparam(rnd_crv, n_re + 1, stype);
        % Center the reparameterized closed curve with current weights
        % (for the reference, always use uniform centering since weights
        %  apply to the n_re-point representation after closure removal)
        opts.RefShape = (eye(n_re+1) - 1/(n_re+1)*ones(n_re+1,n_re+1)) * Xref;
    else
        % Open curves: the FIRST curve, deduplicated and reparameterized at
        % n_re points (at QuadNodes when given) -- the open analog of the
        % closed default; centered below.  It is used only under 'either';
        % 'given' never aligned open curves.
        if isempty(quad_nodes)
            opts.RefShape = planar_reparam(unique_lndmk(CRV{1}), n_re, stype);
        else
            opts.RefShape = planar_reparam(unique_lndmk(CRV{1}), n_re, stype, ...
                                           'Nodes', quad_nodes);
        end
    end
end
ref_shp = opts.RefShape;

%% ---- Open reference under 'either' --------------------------------------
% Open curves are aligned only under 'either', against a reference with the
% curves' own n_re rows, centered with their weights.
if ~CLSD && either
    % Reversing an open curve's rows reads it at the mirrored nodes with the
    % mirrored weights.  That is the curve traced backwards only when nodes
    % and weights are symmetric under reversal; anything else would silently
    % re-weight the curve, so refuse it.
    if ~isempty(opts.QuadWeights) && max(abs(w - flipud(w))) > 1e-12
        error('SRQD:asymmetricQuadrature', ...
            ['Traversal ''either'' reads an open curve in reverse order, which ', ...
             'needs quadrature weights symmetric under reversal (w == flipud(w); ', ...
             'uniform and Gauss-Legendre are). Use ''Traversal'', ''given'' to ', ...
             'keep the supplied order.']);
    end
    if ~isempty(quad_nodes) && max(abs(quad_nodes(:) + flipud(quad_nodes(:)) - 1)) > 1e-12
        error('SRQD:asymmetricQuadrature', ...
            ['Traversal ''either'' reads an open curve in reverse order, which ', ...
             'needs quadrature nodes symmetric about 1/2 (nodes + flipud(nodes) ', ...
             '== 1). Use ''Traversal'', ''given'' to keep the supplied order.']);
    end
    if size(ref_shp, 1) ~= n_re
        if isempty(quad_nodes)
            ref_shp = planar_reparam(unique_lndmk(ref_shp), n_re, stype);
        else
            ref_shp = planar_reparam(unique_lndmk(ref_shp), n_re, stype, ...
                                     'Nodes', quad_nodes);
        end
    end
    ref_shp = (eye(n_re) - ones(n_re,1)*w') * ref_shp;
end

%% ---- Reference self-check under 'either' --------------------------------
% A mirror-symmetric reference ties the two traversals of every curve, and
% rounding then decides whether a curve or its mirror image represents it.
% Say so rather than return arbitrary coordinates quietly.
if either
    gap = self_traversal_gap(ref_shp(1:n_re,:), CLSD);
    if gap < 1e-8
        warning('SRQD:mirrorSymmetricReference', ...
            ['SRQD: the reference shape fits its own reversal as well as itself ', ...
             '(relative gap %.1e), so it is mirror-symmetric. Under Traversal ', ...
             '''either'' the two traversals of every curve then tie, and rounding ', ...
             'decides whether a curve or its mirror image represents it. Pass an ', ...
             'asymmetric reference such as chiral_reference(n_re), or ', ...
             '''Traversal'', ''given''.'], gap);
    end
end

%% ---- Preallocate (d-dimensional embedding) ------------------------------
X = zeros(n_re,d,N); Xpol = zeros(n_re,d,N);
pi_inv = zeros(d,d,N); evals = zeros(N,d); R = zeros(d,d,N);
L = zeros(N,1); b = zeros(N,d);
rev = false(N,1); margin = nan(N,1);

%% ---- Main loop ----------------------------------------------------------
parfor i=1:N
    % check for closure or duplicate landmarks
    curve = unique_lndmk(CRV{i});
    rev_i = false; margin_i = NaN;
    if CLSD % closed curves
        % close (convention for arc-length reparameterization).  Guard
        % against double-closure: arc-default unique_lndmk preserves any
        % existing closing duplicate, whereas the previous pairwise default
        % stripped it.  Skip the append when the curve is already closed.
        if norm(curve(1,:) - curve(end,:)) > 1e-10
            curve = [curve; curve(1,:)];
        end

        % reparameterize uniformly and dilate
        if isempty(quad_nodes)
            [Xscl, L(i)] = planar_reparam(curve, n_re + 1, stype);
        else
            % Build nodes for n_re+1 points (closure point included)
            % Map quad_nodes from [0,1] in n_re-space to n_re+1-space
            nodes_ext = [quad_nodes(:); 1.0];
            [Xscl, L(i)] = planar_reparam(curve, n_re + 1, stype, ...
                                           'Nodes', nodes_ext);
        end

        % compute weighted barycenter
        b(i,:) = L(i) * (w' * Xscl(1:end-1,:));

        % center using quadrature weights (remove duplicate closure point)
        Xscl = (eye(n_re) - ones(n_re,1)*w') * Xscl(1:end-1,:);

        % align to centered archetype
        scl = max(vecnorm(Xscl,2,2)) / max(vecnorm(ref_shp,2,2));
        target = scl*ref_shp(1:n_re,:);
        [Xmtch,~,~,Ri,objf] = cycl_procrustes(Xscl, target);
        if either
            % The cyclic shifts never reverse the landmark order, and the
            % reflections in O(2) act on coordinates, not on that order: a
            % curve traced backwards would be fitted as its mirror image.
            % So try the reversed order as well and keep the better fit.
            [Xr,~,~,Rr,objr] = cycl_procrustes(flipud(Xscl), target);
            [rev_i, margin_i] = pick_traversal(max(objf), max(objr));
            if rev_i
                Xmtch = Xr; Ri = Rr;
            end
        end
        R(:,:,i) = Ri;

    else % open
        % reparameterize uniformly and dilate
        if isempty(quad_nodes)
            [Xscl, L(i)] = planar_reparam(curve, n_re, stype);
        else
            [Xscl, L(i)] = planar_reparam(curve, n_re, stype, ...
                                           'Nodes', quad_nodes);
        end

        % compute weighted barycenter
        b(i,:) = L(i) * (w' * Xscl);

        % center with quadrature weights
        Xc = (eye(n_re) - ones(n_re,1)*w') * Xscl;
        if either
            % An open curve has no cyclic shifts, so the search is the better
            % of its two orientations, each with its optimal orthogonal map.
            [Of, fit_f] = orthogonal_fit(Xc, ref_shp);
            [Or, fit_r] = orthogonal_fit(flipud(Xc), ref_shp);
            [rev_i, margin_i] = pick_traversal(fit_f, fit_r);
            if rev_i
                Xc = flipud(Xc); Ri = Or;
            else
                Ri = Of;
            end
            Xmtch = Xc * Ri;
        else
            Xmtch = Xc;
            Ri = eye(d);
        end
        R(:,:,i) = Ri;
    end
    rev(i) = rev_i; margin(i) = margin_i;

    % assign (uncentered) aligned, rescaled, & reparameterized landmarks
    X(:,:,i) = L(i)*Xmtch*R(:,:,i)' + repmat(b(i,:),n_re,1);

    % SRQD: standardize scaled and aligned shape (weighted)
    [~,Xpol(:,:,i),~,~,P,eig_vals] = affine_trans(Xmtch, w);

    % dilate generalized scales and eigenvalues
    pi_inv(:,:,i) = L(i)*P; evals(i,:) = L(i)*eig_vals;
end

%% ---- Build output struct ------------------------------------------------
SST.Xre = X; SST.b = b;
SST.Xstnd = Xpol; SST.P = pi_inv; SST.evals = evals;
SST.clsd_cond = CLSD;
if either
    SST.reversed = rev;
    SST.traversal_margin = margin;
end


% =========================================================================
%  LOCAL FUNCTIONS
% =========================================================================

function [rev, margin] = pick_traversal(fit_given, fit_reversed)
%PICK_TRAVERSAL  Keep the reversed traversal only when it fits strictly
%   better; also return the relative gap between the two fits.
rev = fit_reversed > fit_given;
top = max(fit_given, fit_reversed);
if top > 0
    margin = abs(fit_given - fit_reversed) / top;
else
    margin = 0;
end


function [O, fit] = orthogonal_fit(X, Y)
%ORTHOGONAL_FIT  Orthogonal Procrustes: the O maximizing trace(O'*X'*Y), and
%   that maximum (the nuclear norm of X'*Y).
[U, S, V] = svd(X' * Y);
O = U * V';
fit = sum(diag(S));


function gap = self_traversal_gap(ref, closed)
%SELF_TRAVERSAL_GAP  Relative gap between a reference's best fit to itself
%   and to its own reversal.  Zero, to rounding, means the reference matches
%   its mirror image, so under 'either' the two traversals of every curve tie.
Y = ref - repmat(mean(ref, 1), size(ref, 1), 1);
if closed
    [~,~,~,~,objf] = cycl_procrustes(Y, Y);
    [~,~,~,~,objr] = cycl_procrustes(flipud(Y), Y);
    f = max(objf); r = max(objr);
else
    [~, f] = orthogonal_fit(Y, Y);
    [~, r] = orthogonal_fit(flipud(Y), Y);
end
if f > 0
    gap = abs(f - r) / f;
else
    gap = 0;
end
