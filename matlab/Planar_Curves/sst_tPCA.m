function [SST1, SST2, X0, U_r, P0, L_r] = sst_tPCA(r, n_re, X1, X2, params, stype)
%SST_TPCA  Tangent-space PCA for two shape ensembles on the product manifold.
%
%   [SST1, SST2, X0, U_r, P0, L_r] = SST_TPCA(R, N_RE, X1, X2, PARAMS,
%   STYPE) builds a tangent-space representation of two collections of
%   planar curves and performs Principal Geodesic Analysis (PGA)
%   separately on the Grassmannian and the SPD components from the
%   Square-Root Quadrature Decomposition (SRQD).  The output structs
%   SST1 and SST2 contain the SRQD tensors for each group together with
%   the low-dimensional PGA coordinates, distances, and the original
%   indices.
%
%   Inputs:
%     r      - Target dimensionality of the Grassmannian PGA
%              (1 <= r <= min(N, d*(n_re-d)), the dimension of the
%              Gr(d, n_re) horizontal space; = 2*n_re-4 for planar d=2),
%              where N is the total number of samples in X1 and X2 and d
%              is the ambient embedding dimension (2 planar, 3 space).
%     n_re   - Number of landmarks used for spline collocation (curves
%              are re-parameterized to have exactly n_re points).
%     X1     - Cell array; each cell contains a K-by-2 matrix of (x,y)
%              coordinates describing a single curve (first group).
%     X2     - Cell array; each cell contains a K-by-2 matrix of (x,y)
%              coordinates describing a single curve (second group).
%     params - Structure with fields required for downstream MMD testing:
%                .sig     - Gaussian kernel length-scale (-1 triggers the
%                           median-distance heuristic).
%                .shuff   - Number of bootstrap permutations.
%                .alpha   - Desired Type-I error rate.
%                .version - 'custom' or 'matlab' MMD implementation.
%                .i_PGA   - (Optional) Logical index vector of length N
%                           selecting the subset of samples used for PGA.
%                           If omitted, all samples are used.
%                .traversal - (Optional) 'either' (default) or 'given',
%                           forwarded to SRQD's 'Traversal'.  'either'
%                           registers each curve in whichever direction of
%                           traversal fits the reference better, so a curve
%                           and its mirror image coincide; 'given' reproduces
%                           earlier outputs exactly.
%                .ref_shape - (Optional) Reference shape, forwarded to SRQD's
%                           'RefShape': an (n_re+1)-by-d array, or a function
%                           of n_re such as @chiral_reference, which serves a
%                           grid of landmark counts where one array cannot.
%                           Default: SRQD's own, the first curve of X1.
%                .cut     - (Optional) true removes shapes past the convexity
%                           radius pi/4 (Gr_PGA's 'cut') from the POOLED
%                           ensemble before either factor is fitted, so the
%                           Grassmannian and SPD factors see one population.
%                           Default false.  SST1 and SST2 may then hold fewer
%                           shapes than X1 and X2; each gains a logical .kept
%                           over its original curves, and an error is raised
%                           if either side falls below 2 shapes.
%     stype  - String specifying the cubic-spline type passed to csape.
%              Use 'periodic' for closed curves or any non-periodic type
%              such as 'natural' or 'clamped'.
%
%   Outputs:
%     SST1   - Struct produced by SRQD for the first group, augmented
%              with fields .gr_coords, .spd_coords (PGA normal
%              coordinates) and .dGr, .dSPD,
%              .dProd (radii from the intrinsic means, each measured in
%              its own retained PGA model -- see Notes).
%     SST2   - Struct produced by SRQD for the second group, augmented
%              in the same way as SST1.
%     X0     - Intrinsic (geodesic) mean of all standardized shapes on
%              the Grassmannian (output of Gr_intrinsicmean).
%     U_r    - (n_re*d)-by-r matrix whose columns span the r-dimensional
%              tangent subspace obtained from Grassmannian PGA.
%     P0     - Intrinsic mean of the SPD scaling matrices (output of
%              SPD_intrinsicmean).
%     L_r    - (d(d+1)/2)-by-r matrix whose columns span the principal
%              geodesics in the SPD component (output of SPD_PGA; 3 rows
%              for planar d=2).
%
%   Notes:
%     - Reference curve: params.ref_shape when supplied, otherwise SRQD's
%       default, the first curve of X1, re-parameterized (n_re+1 points
%       closed, n_re open) and centered.  Open curves use it only under
%       traversal 'either'.
%     - SRQD is called ONCE on [X1, X2], so both ensembles share that
%       reference, and the result is split with sst_subset.  SRQD is
%       per-curve independent, so this equals two calls against one shared
%       reference (as evie.mmd.sst_tPCA does).
%     - Grassmannian PGA: all standardized shapes are concatenated,
%       their intrinsic mean X0 is computed via Gr_intrinsicmean, and
%       PGA on Gr(n,2) is performed with Gr_PGA, yielding the basis U_r
%       and the normal-coordinate matrix T (size r-by-(N1+N2)).
%     - SPD PGA: the scaling matrices from both groups are concatenated,
%       their intrinsic mean P0 is obtained with SPD_intrinsicmean, and
%       SPD_PGA returns the basis L_r and the coordinate matrix S.
%     - Distances from the intrinsic means are computed as:
%         dGr  = sqrt(sum(T(1:r,:).^2, 1))
%         dSPD = sqrt(sum(S.^2, 1))
%       Both are radii in the RETAINED PGA MODEL, not full manifold
%       distances, and that is deliberate: selecting r is the claim that
%       the retained modes carry the structure, so the radius should
%       follow that selection rather than the full ambient tangent.  The
%       SPD factor is run at the full spd_dim = d(d+1)/2 because a
%       3-dimensional tangent space (planar d=2) has no nuisance modes to
%       drop, so its model radius and its manifold distance coincide.
%       Where the FULL manifold distance is needed -- notably the
%       cut-locus test, whose pi/4 threshold is a property of Gr(p,n) and
%       must not depend on r -- use the DIST output of Gr_PGA.
%         dProd = sqrt((dGr/max(dGr)).^2 + (dSPD/max(dSPD)).^2)
%     - The first N1 columns of all coordinate and distance arrays
%       belong to group 1 (SST1); the remaining columns to group 2
%       (SST2).
%
%   Example:
%     [SST1, SST2, X0, U_r, P0, L_r] = sst_tPCA(3, 150, X1, X2, ...
%         params, 'periodic');
%
%   See also:
%     SRQD, Gr_PGA, SPD_PGA, Gr_intrinsicmean, SPD_intrinsicmean,
%     planar_reparam, pMMD, sst_approx
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% ambient embedding dimension (2 planar, 3 space curves)
d = size(X1{1}, 2);

% direction of traversal (see SRQD): 'either' unless params says otherwise
traversal = 'either';
if isfield(params, 'traversal') && ~isempty(params.traversal)
    traversal = params.traversal;
end

% reference shape (see SRQD): SRQD's default unless params supplies one, as
% an array or as a function of n_re such as @chiral_reference
ref_args = {};
if isfield(params, 'ref_shape') && ~isempty(params.ref_shape)
    ref_shape = params.ref_shape;
    if isa(ref_shape, 'function_handle')
        ref_shape = ref_shape(n_re);
    end
    ref_args = {'RefShape', ref_shape};
end

% Square Root Quadrature Decomposition, ONE call over both ensembles.
% Two-sample tests need both ensembles to share one reference shape, and
% SRQD's default -- the first curve, here X1{1} -- is shared that way for
% open curves as well as closed ones.  (A straight segment would not do:
% reversed, it is the same segment turned by pi, so under 'either' it would
% tie every curve.)
N1 = numel(X1); N2 = numel(X2);
disp('Compute SRQD (Nystrom) for both ensembles ... '); tic;
SST = SRQD([X1(:); X2(:)]', n_re, stype, ref_args{:}, 'Traversal', traversal);
disp(['Finished in ', num2str(toc),' sec.'])
SST1 = srqd_part(SST, 1:N1);
SST2 = srqd_part(SST, N1+1:N1+N2);

% infer final sample sizes from standardization routine
N1 = size(SST1.Xstnd, 3); N2 = size(SST2.Xstnd, 3);

% assign learning indices if they exist
if isfield(params,'i_PGA')
    i_PGA = params.i_PGA;
elseif ~isfield(params,'i_PGA')
    i_PGA = true(N1+N2,1);
end

%% Grassmannian coords
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compute an intrinsic mean?
X0 = Gr_intrinsicmean(cat(3, SST1.Xstnd, SST2.Xstnd));
% or center at archetype?
%  circ = [-sin(2*pi*linspace(0,1,n_re+1)'), cos(2*pi*linspace(0,1,n_re+1)')];
% [~,X0] = affine_trans(circ(1:n_re,:));
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

do_cut = isfield(params, 'cut') && ~isempty(params.cut) && logical(params.cut);

% compute PGA over Gr(n,2)
disp('Running Gr(n,2) Principal Geodesic Analysis ...')
tic;
if do_cut
    % Prune the POOLED ensemble.  Every sample carries its index through
    % Gr_PGA's struct mode (sst_subset prunes it with the rest), so the
    % survivors can be returned to the side they came from.  Done before the
    % SPD factor, which must run on the same population.
    pooled = srqd_part(SST, 1:N1+N2);
    pooled.sample_id = (1:N1+N2)';
    [U_r, ~, T, pooled, X0] = Gr_PGA(X0, pooled, r, i_PGA, 'cut', true);
    kept = false(N1+N2, 1);
    kept(pooled.sample_id) = true;
    if ~all(kept)
        k1 = kept(1:N1); k2 = kept(N1+1:end);
        if sum(k1) < 2 || sum(k2) < 2
            error('sst_tPCA:cutTooFew', ...
                  ['Cut-locus removal left ensemble sizes (%d, %d); a two-sample ' ...
                   'comparison needs at least 2 shapes per side. The ensembles ' ...
                   'are too dispersed for the convexity radius pi/4 -- inspect ' ...
                   'them, or run with params.cut = false.'], sum(k1), sum(k2));
        end
        SST1 = rmfield(srqd_part(pooled, find(pooled.sample_id <= N1)), 'sample_id');
        SST2 = rmfield(srqd_part(pooled, find(pooled.sample_id > N1)), 'sample_id');
        SST1.kept = k1; SST2.kept = k2;
        i_PGA = i_PGA(kept);
        N1 = sum(k1); N2 = sum(k2);
    end
else
    [U_r, ~, T] = Gr_PGA(X0, cat(3, SST1.Xstnd, SST2.Xstnd), r, i_PGA);
end
pga_run_time = toc;
disp(['Finished PGA in ', num2str(pga_run_time),' sec.'])
% Removal can leave fewer modes than r (Gr_PGA caps the rank at N - 1).
r = min(r, size(T, 1));

%% SPD coords
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% compute intrinsic mean?
P0 = SPD_intrinsicmean(cat(3, SST1.P, SST2.P));
% or center at archetype?
% P0 = eye(2);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% compute PGA over SPD.  SPD(d) tangent vectors vectorize to d(d+1)/2
% components (= 3 for planar d=2).
spd_dim = d*(d+1)/2;
disp('Running SPD Principal Geodesic Analysis ...')
 tic; [L_r, ~, S] = SPD_PGA(P0, cat(3, SST1.P, SST2.P), spd_dim, i_PGA); pga_run_time = toc;
disp(['Finished PGA in ', num2str(pga_run_time),' sec.'])

%% Distances
% Grassmannian
dGr = sqrt(sum(T(1:r,:).^2,1))';
% SPD determinant
dSPD = sqrt(sum(S.^2,1))';
% normalized version
% dSPD = dist_SPD(P0, cat(3, pi_inv1, pi_inv2));
% product metric
dProd = sqrt(sum([dGr/max(dGr), dSPD/max(dSPD)].^2,2));

%% Partition coordinates
SST1.gr_coords = T(1:r,1:N1); SST2.gr_coords = T(1:r,N1+1:end);
SST1.spd_coords = S(:,1:N1); SST2.spd_coords = S(:,N1+1:end);

% assign distances
SST1.dGr = dGr(1:N1); SST2.dGr = dGr(N1+1:end);
SST1.dSPD = dSPD(1:N1); SST2.dSPD = dSPD(N1+1:end);
SST1.dProd = dProd(1:N1); SST2.dProd = dProd(N1+1:end);


function S = srqd_part(SST, idx)
%SRQD_PART  The samples IDX of an SRQD struct, field by field.  Explicit
%   rather than sst_subset, whose shape heuristics cannot tell the sample
%   axis of the N-by-d fields (b, evals) when N equals d.
S.Xre = SST.Xre(:,:,idx); S.b = SST.b(idx,:);
S.Xstnd = SST.Xstnd(:,:,idx); S.P = SST.P(:,:,idx); S.evals = SST.evals(idx,:);
S.clsd_cond = SST.clsd_cond;
if isfield(SST, 'sample_id')
    S.sample_id = SST.sample_id(idx);
end
if isfield(SST, 'reversed')
    S.reversed = SST.reversed(idx);
    S.traversal_margin = SST.traversal_margin(idx);
end
