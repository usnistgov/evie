function P = pooled_sst(ensembles, n_re, r, varargin)
%POOLED_SST  Several curve ensembles in ONE shared SST chart.
%
%   P = POOLED_SST(ENSEMBLES, N_RE, R) runs SRQD, the Grassmannian and SPD
%   Karcher means and PGA once over the pooled curves of every ensemble, so a
%   distance means the same thing in every ensemble.  Run separately, each
%   ensemble would get
%     - its own SRQD reference shape, which fixes each curve's rotation and,
%       for closed curves, its seam, so the ensembles sit in different charts;
%     - its own Karcher means X0 / P0 and PGA bases, so a distance would say
%       "how unusual for THIS ensemble";
%     - its own max-normalization of dProd, so dProd = 0.5 would mean half of
%       this ensemble's largest distance, not a fixed amount of shape change.
%   POOLED_SST removes all three: one reference for every curve, one mean and
%   one PGA basis on each factor from the pooled samples, one normalization.
%   It is sst_tPCA's two-ensemble construction generalized to any number of
%   ensembles, without the MMD parameters.  This is what justifies comparing
%   distances across ensembles.  Twin of evie.planar_curves.pooled_sst,
%   gated by check_pooled_sst_parity.m.
%
%   P = POOLED_SST(..., 'Stype', S, 'RefShape', REF, 'Traversal', T)
%     'Stype'     - spline type, as for SRQD (default 'periodic').
%     'RefShape'  - Procrustes reference for every curve: an (N_RE+1)-by-2
%                   array, or a function of N_RE such as @chiral_reference.
%                   Default for 'periodic': the first curve of the first
%                   ensemble, reparameterized at N_RE+1 points and centered,
%                   so ensemble ORDER chooses the chart.  Pass a fixed,
%                   asymmetric template to make it independent of order
%                   (chiral_reference has neither rotational nor mirror
%                   symmetry).  For open curves the default is SRQD's,
%                   likewise the first curve.
%     'Traversal' - 'either' (default) or 'given', forwarded to SRQD.
%
%   Inputs:
%     ensembles - Cell array of ensembles, each a cell array of curves
%                 (m_i-by-2 arrays), as SRQD takes them.
%     n_re      - Landmarks per curve after reparameterization.
%     r         - Grassmannian PGA rank.
%
%   Output P, a struct with Python's field names.  Sample order follows the
%   input: all of ensemble 1, then all of ensemble 2, and so on.
%     .srqd        SRQD struct of every curve against the one reference.
%     .group       N-by-1 ensemble index, numbered from 1 (Python counts from
%                  0); P.group == k selects ensemble k.
%     .ref_shape   The reference used ([] for open curves left at SRQD's
%                  default).
%     .X0, .P0     Pooled Grassmannian and SPD intrinsic means.
%     .gr_coords   R-by-N Grassmannian normal coordinates in the pooled basis.
%     .spd_coords  d(d+1)/2-by-N SPD normal coordinates at P0 (full rank).
%     .dist        N-by-1 full geodesic distance from X0: the quantity to
%                  check against the convexity radius pi/4.
%     .dGr, .dSPD  N-by-1 norms of gr_coords and spd_coords: radii in the
%                  retained models.
%     .dProd       N-by-1 sqrt((dGr/max dGr)^2 + (dSPD/max dSPD)^2), both
%                  maxima taken over the POOL.
%
%   No cut-locus removal and no worker count: the same scope as Python.
%
%   See also: SRQD, sst_tPCA, Gr_PGA, SPD_PGA, chiral_reference
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

opts = struct('Stype', 'periodic', 'RefShape', [], 'Traversal', 'either');
if mod(numel(varargin), 2) ~= 0
    error('pooled_sst:badArgs', 'Options come in name-value pairs.');
end
names = fieldnames(opts);
for k = 1:2:numel(varargin)
    hit = strcmpi(names, varargin{k});
    if ~any(hit)
        error('pooled_sst:badOption', 'Unknown option ''%s''.', varargin{k});
    end
    opts.(names{hit}) = varargin{k+1};
end

sizes = cellfun(@numel, ensembles(:))';
if isempty(sizes) || any(sizes == 0)
    error('pooled_sst:emptyEnsemble', ...
        'every ensemble needs at least one curve; got sizes %s', mat2str(sizes));
end
curves = {};
for k = 1:numel(ensembles)
    curves = [curves, reshape(ensembles{k}, 1, [])]; %#ok<AGROW>
end
if numel(curves) < 3
    error('pooled_sst:tooFewCurves', ...
        'need at least 3 curves in total; got %d', numel(curves));
end
group = zeros(numel(curves), 1);
first = 1;
for k = 1:numel(sizes)
    group(first:first + sizes(k) - 1) = k;
    first = first + sizes(k);
end

ref = opts.RefShape;
if isa(ref, 'function_handle')
    ref = ref(n_re);                       % e.g. @chiral_reference
end
if isempty(ref) && strcmpi(opts.Stype, 'periodic')
    % The construction Python's pooled_sst and SRQD's own default use: the
    % first curve, reparameterized at n_re + 1 points and centered.
    Xre = planar_reparam(curves{1}, n_re + 1, 'periodic');
    ref = (eye(n_re + 1) - ones(n_re + 1) / (n_re + 1)) * Xre;
end

if isempty(ref)
    S = SRQD(curves, n_re, opts.Stype, 'Traversal', opts.Traversal);
else
    S = SRQD(curves, n_re, opts.Stype, 'RefShape', ref, 'Traversal', opts.Traversal);
end

X0 = Gr_intrinsicmean(S.Xstnd);
[~, ~, T, DIST] = Gr_PGA(X0, S.Xstnd, r);
d = size(S.P, 1);
P0 = SPD_intrinsicmean(S.P);
[~, ~, L] = SPD_PGA(P0, S.P, d*(d+1)/2);

dGr = sqrt(sum(T.^2, 1))';
dSPD = sqrt(sum(L.^2, 1))';
dProd = sqrt((dGr / max(max(dGr), 1e-12)).^2 + (dSPD / max(max(dSPD), 1e-12)).^2);

% Fields one at a time: struct(...) would expand a cell-valued argument.
P = struct();
P.srqd = S;           P.group = group;      P.ref_shape = ref;
P.X0 = X0;            P.P0 = P0;
P.gr_coords = T;      P.spd_coords = L;     P.dist = DIST(:);
P.dGr = dGr;          P.dSPD = dSPD;        P.dProd = dProd;

end
