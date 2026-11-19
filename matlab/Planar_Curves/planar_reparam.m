function [Xre, L, nml, kappa, gauge, c, xfun, yfun, tre, srvf] = planar_reparam(X, n, CONDS, varargin)
%PLANAR_REPARAM  Re-parameterize a planar curve by arclength using splines.
%
%   [XRE, L, NML, KAPPA, GAUGE, C, XFUN, YFUN, TRE, SRVF] =
%   PLANAR_REPARAM(X, N, CONDS) takes an M-by-2 array X of sampled
%   points, a desired number of landmarks N, and a spline condition string
%   CONDS.  It returns a uniformly arclength-sampled curve XRE together
%   with geometric quantities useful for further analysis.
%
%   The core engine uses Gauss-Legendre quadrature to compute arc-length
%   and a PCHIP inverse map to evaluate the spline at uniform arc-length
%   positions. This ensures the output measure is with respect to
%   arc-length, which is essential for rigid invariance of downstream
%   Grassmannian/SPD geometry.
%
%   Inputs:
%     X     - M-by-d matrix of raw sampled points (ordered along curve),
%             where d is the ambient dimension (2 for planar curves, 3 for
%             space curves).  The arc-length engine is generic in d; the
%             geometric outputs nml/kappa/srvf are planar (d=2) quantities
%             and are returned empty for d>2.  The 'cheb' path is d=2 only.
%     n     - Desired number of landmarks after re-parameterization.
%     CONDS - String specifying the spline end-condition.
%               csape types: 'complete','not-a-knot','periodic','second',
%                            'variational'
%               interp1 types: 'linear','nearest','next','previous',
%                              'spline','pchip','cubic'
%               chebfun: 'cheb' or 'chebfun' (MATLAB only, not Octave)
%
%   Name-value options:
%     'Nodes'  - n-by-1 vector of arc-length-space nodes in [0,1] at
%                which to sample the curve (default: linspace(0,1,n)').
%                Nodes are mapped through the arc-length inverse Xi
%                before evaluating the spline.  This means Gauss-Legendre
%                nodes sample the curve at those positions relative to
%                arc-length — the correct measure for quadrature.
%
%   Outputs:
%     Xre   - n-by-d matrix of re-parameterized points (length-normalized).
%     L     - Total arc-length of the spline (scalar).
%     nml   - n-by-2 array of unit normal vectors (planar; [] for d>2).
%     kappa - Curvature values at each landmark (n-by-1; [] for d>2).
%     gauge - Maximum chordal segment length (used for scaling).
%     c     - Spline representation of the curve for downstream evaluation.
%             Type depends on CONDS:
%               * 'cheb'/'chebfun' -> a chebfun object.  Callers can use
%                 chebfun-overloaded methods (e.g. diff(c) returns the
%                 derivative chebfun; c(t) evaluates at points).
%               * csape / interp1 modes -> an anonymous function handle
%                 c(s) = [ppval(xfun,s), ppval(yfun,s)] over s in [0,1].
%             Callers that need chebfun semantics (diff, integration over
%             a range, etc.) MUST use 'cheb' mode and treat c as a chebfun.
%     xfun  - PP representation of x-coordinate (empty for chebfun).
%     yfun  - PP representation of y-coordinate (empty for chebfun).
%     tre   - n-by-1 vector of uniform arc-length parameter values in [0,1].
%     srvf  - Function handle for the square-root velocity function.
%
%   Notes:
%     - Arc-length pipeline (non-chebfun):
%       1. Build csape/interp1 spline g(t) from chordal pre-parameterization
%       2. Compute arc-length function Xi_inv(t) = integral_0^t ||g'(s)|| ds
%          via Gauss-Legendre quadrature (order 3, exact for cubics)
%       3. Invert to get Xi: [0,1] -> [0,1] via PCHIP (arc-length -> param)
%       4. Evaluate Xre = g(Xi(tre)) where tre are arc-length-space nodes
%     - The chebfun path is preserved for CONDS = 'cheb'/'chebfun'.
%       Chebfun handles its own parameterization; geometric outputs are
%       computed from chebfun's diff().
%
%   Example:
%     X = [cos(linspace(0,2*pi,200))', sin(linspace(0,2*pi,200))'];
%     [Xre, L] = planar_reparam(X, 100, 'periodic');
%     plot(X(:,1), X(:,2), '.-'); hold on;
%     plot(L*Xre(:,1), L*Xre(:,2), 'r.-');
%
%   See also:
%     unique_lndmk, GaussNodesandWeights, SRQD
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('Nodes', []);
k = 1;
while k <= numel(varargin)
    if ischar(varargin{k}) && isfield(opts, varargin{k})
        opts.(varargin{k}) = varargin{k+1};
        k = k + 2;
    else
        k = k + 1;
    end
end

%% ---- Closure convention -------------------------------------------------
% Closure is either RAW -- the caller supplied the (n+1)'th point duplicating
% the first -- or IMPLIED by selecting a periodic spline.  A periodic spline
% ALWAYS implies a closed curve; there is no third state.
%
% The raw condition is detected BEFORE unique_lndmk, and re-asserted after, so
% the dedup cannot silently change the flag or the convention.  Today 'arc'
% mode happens to leave the seam alone -- it removes *consecutive* duplicates
% and the seam point duplicates the FIRST point, not the previous one -- but
% nothing in that routine knows the seam is special, so the invariant is
% enforced here rather than inherited by luck.
%
% Historically this was left to callers: Planar_Demo.m passes [X; X(1,:)] by
% hand, while quickstart_demo.m does not, and an unclosed periodic curve then
% silently lost its closing segment (~0.8% of arc length on a 60-point
% ellipse).  The convention now lives in exactly one place: here.
CLOSE_TOL = 1e-10;   % matches evie/planar_curves/arc_length_reparam.py
is_periodic = strcmpi(CONDS, 'periodic');
raw_closed  = size(X,1) > 1 && norm(X(1,:) - X(end,:)) <= CLOSE_TOL;

%% ---- Pre-processing -----------------------------------------------------
% remove arc-length-close duplicates
X = unique_lndmk(X, 'arc', 1e-7);

% Re-assert closure after dedup: a curve that arrived closed stays closed, and
% a periodic spline request closes an open curve.
if (raw_closed || is_periodic) && norm(X(1,:) - X(end,:)) > CLOSE_TOL
    X = [X; X(1,:)];
end

% Post-condition, asserted rather than assumed.  The entire cost of this
% defect was its silence, so a periodic curve that is still open here is a
% programming error and must say so.
if is_periodic && norm(X(1,:) - X(end,:)) > CLOSE_TOL
    error('PLANAR_REPARAM:notClosed', ...
        ['Periodic spline requires a closed curve, but the closure step ' ...
         'left a gap of %.3e.  This is an internal error, not bad input.'], ...
        norm(X(1,:) - X(end,:)));
end

% ambient embedding dimension (2 for planar curves, 3 for space curves, ...)
p = size(X, 2);

% chordal length scales
dt = [0; sqrt(sum(diff(X).^2, 2))];
gauge = max(dt);
t0 = cumsum(dt);
L_lin = max(t0);

% initialize optional outputs
xfun = []; yfun = [];

%% ---- Chebfun path -------------------------------------------------------
csape_CONDS = {'complete','not-a-knot','periodic','second','variational'};
interp1d_CONDS = {'linear','nearest','next','previous','spline','pchip','cubic'};

if max(strcmpi(CONDS, {'cheb','chebfun'})) == 1
    % The chebfun path (Lipschitz estimation) computes a planar normal and
    % scalar curvature; it is only used by the d=2 pipeline.
    if p ~= 2
        error('PLANAR_REPARAM:chebPlanarOnly', ...
            'The ''cheb'' path is implemented for planar curves (p=2) only; got p=%d.', p);
    end
    % Chebfun handles its own parameterization
    c_cheb = chebfun(X, 'equi');
    tre = linspace(-1, 1, n)';

    % tangent and acceleration
    tan_c = diff(c_cheb); acc_c = diff(tan_c);
    dx = tan_c(tre)*[1;0]; dy = tan_c(tre)*[0;1];
    ddx = acc_c(tre)*[1;0]; ddy = acc_c(tre)*[0;1];

    % normals and curvature
    speed = sqrt(dx.^2 + dy.^2);
    nml = [dx, dy]./repmat(speed, 1, 2) * [0 1; -1 0];
    kappa = abs(dx.*ddy - dy.*ddx) ./ speed.^3;

    % evaluate
    Xre = c_cheb(tre);
    L = L_lin;
    % Return the chebfun directly (NOT @(t) c_cheb(t)).  Wrapping it in a
    % MATLAB anonymous function handle silently strips chebfun's overloaded
    % methods — downstream callers like sst_rmse and plot_PGA_modes call
    % diff(c) expecting chebfun's derivative chebfun, not MATLAB's array
    % diff (which errors with "Incorrect number of types of inputs or
    % outputs for function diff").  This was the root cause of a v1.0.0
    % regression caught only when running on MATLAB+chebfun (an Octave-only
    % machine skips this branch via has_cheb=false).
    c = c_cheb;
    srvf = [];
    return;
end

%% ---- Arc-length pipeline (core engine) ----------------------------------
% Scale to [0,1]
t = t0 / L_lin;

% Build one spline interpolant per coordinate (dimension-generic).  For p=2
% this is identical to the previous explicit x/y construction.
if max(strcmpi(CONDS, csape_CONDS)) == 1
    funs = cell(1, p);
    for j = 1:p
        funs{j} = csape(t, X(:,j), CONDS);
    end
elseif max(strcmpi(CONDS, interp1d_CONDS)) == 1
    funs = cell(1, p);
    for j = 1:p
        funs{j} = interp1(t, X(:,j), CONDS, 'pp');
    end
else
    error('PLANAR_REPARAM:badConds', ...
        'Unknown spline condition ''%s''.', CONDS);
end

% Backward-compatible coordinate-pp outputs (empty beyond available dims).
xfun = funs{1};
if p >= 2, yfun = funs{2}; else, yfun = []; end

% Vectorized evaluators over all p coordinates -> (numel(s) x p).
pp_eval  = @(s) cell2mat(cellfun(@(f) ppval(f, s),        funs, 'UniformOutput', false));
dpp_eval = @(s) cell2mat(cellfun(@(f) ppval(fnder(f), s), funs, 'UniformOutput', false));

% Parametric curve function handle
c = @(s) pp_eval(s);

% ---- Step 1: Gauss-Legendre arc-length integration -----------------------
tquad = linspace(0, 1, 1e4)';
nquad = length(tquad);
ord = 3;
[tnodes, wght] = GaussNodesandWeights(ord);

% Affine transform sub-intervals to quadrature nodes
aff_nodes = diff(tquad) * (tnodes' + 1)/2 + tquad(1:end-1);

% Integrate speed ||g'(t)|| over fine grid
% aff_nodes is (nquad-1) x ord; flatten for evaluation, then reshape
aff_flat = aff_nodes(:);
dg = dpp_eval(aff_flat);  % (nquad-1)*ord x 2
speed_flat = sqrt(sum(dg.^2, 2));  % (nquad-1)*ord x 1
speed_matrix = reshape(speed_flat, nquad-1, ord);
Xi_inv = [0; cumsum(diff(tquad) .* (speed_matrix * wght) / 2)];

% Total arc-length
L = Xi_inv(end);

% ---- Step 2: PCHIP inverse map Xi: [0,1] -> [0,1] ----------------------
Xi = pchip(Xi_inv / L, tquad);

% ---- Step 3: Evaluate at arc-length-space nodes --------------------------
if isempty(opts.Nodes)
    tre = linspace(0, 1, n)';
else
    tre = opts.Nodes(:);
end

% Map arc-length nodes through inverse: tre -> parameter space
t_param = ppval(Xi, tre);

% Evaluate reparameterized curve (length-normalized)
Xre = (1/L) * pp_eval(t_param);

% ---- Step 4: Geometric outputs via chain rule ----------------------------
% dt/ds = Xi'(s), so dg/ds = dg/dt * dt/ds
dXi = fnder(Xi);
dXi_vals = ppval(dXi, tre);  % dt/ds at each node

% First derivatives in parameter space
dg_dt = dpp_eval(t_param);
dx_dt = dg_dt(:,1); dy_dt = dg_dt(:,2);

% Chain rule: dg/ds = (1/L) * dg/dt * dt/ds
dx = (1/L) * dx_dt .* dXi_vals;
dy = (1/L) * dy_dt .* dXi_vals;

% Second derivatives for curvature (dimension-generic)
d2pp_eval = @(s) cell2mat(cellfun(@(f) ppval(fnder(f, 2), s), funs, 'UniformOutput', false));
d2Xi = fnder(Xi, 2);
d2Xi_vals = ppval(d2Xi, tre);  % d2t/ds2

d2g_dt2 = d2pp_eval(t_param);
ddx_dt2 = d2g_dt2(:,1); ddy_dt2 = d2g_dt2(:,2);

% Full second derivative: d2g/ds2 = (1/L) * [d2g/dt2 * (dt/ds)^2 + dg/dt * d2t/ds2]
ddx = (1/L) * (ddx_dt2 .* dXi_vals.^2 + dx_dt .* d2Xi_vals);
ddy = (1/L) * (ddy_dt2 .* dXi_vals.^2 + dy_dt .* d2Xi_vals);

% Planar-only geometric outputs: the signed normal (90-degree rotation) and
% scalar curvature are intrinsic to 2D.  SRQD consumes only [Xre, L], so for
% space curves (p > 2) these are returned empty rather than mis-defined.
if p == 2
    % Unit normals (rotate tangent 90 degrees clockwise)
    speed_s = sqrt(dx.^2 + dy.^2);
    nml = [dx, dy] ./ repmat(speed_s, 1, 2) * [0 1; -1 0];

    % Curvature
    kappa = abs(dx.*ddy - dy.*ddx) ./ speed_s.^3;

    % ---- SRVF function handle -------------------------------------------
    reparam_fn = @(s) ppval(Xi, s)';
    dcurve_fn  = @(s) (1/L) * dpp_eval(reparam_fn(s))' .* repmat(ppval(dXi, s)', 1, 2);
    srvf       = @(s) dcurve_fn(s) ./ repmat(vecnorm(dcurve_fn(s)')', 1, 2);
else
    nml = []; kappa = []; srvf = [];
end

end
