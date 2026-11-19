function [Ur, Sigma, T, varargout] = Gr_PGA(X0, X_or_SST, r, varargin)
%GR_PGA  Principal Geodesic Analysis on the Grassmannian.
%
%   [UR, SIGMA, T] = GR_PGA(X0, X, R) performs a single-pass tangent-space
%   PGA on the shape array X centered at the intrinsic mean X0, retaining
%   R principal directions.
%
%   [UR, SIGMA, T] = GR_PGA(X0, X, R, SAMPLEIDX) uses only the samples
%   indicated by SAMPLEIDX for the SVD while projecting all N samples.
%
%   [UR, SIGMA, T, SST, X0] = GR_PGA(X0, SST, R, 'cut', FLAG) accepts an
%   SST struct as the second argument (uses SST.Xstnd as the shape array).
%   When FLAG is true, iteratively removes shapes whose GEODESIC DISTANCE
%   from the mean exceeds pi/4, recomputes the intrinsic mean and PGA until
%   no outliers remain, and prunes all SST fields accordingly.  When FLAG is
%   false the behavior is identical to the standard single-pass call but
%   the pruned (unchanged) SST and X0 are still returned for a uniform
%   calling convention.
%
%   [... , DIST] = GR_PGA(...) additionally returns the exact per-sample
%   geodesic distance from the intrinsic mean, ||Delta||_F, one entry per
%   column of T.  DIST is the LAST output in both modes:
%   [UR,SIGMA,T,DIST] for an array and [UR,SIGMA,T,SST,X0,DIST] for a struct.
%
%   DIST IS NOT sqrt(sum(T.^2)).  T = UR'*DELTA retains only the R principal
%   directions, and since UR has orthonormal columns ||UR'*d|| <= ||d||, with
%   equality only when the tangent lies wholly in span(UR).  The projected
%   norm therefore underestimates distance-from-mean at reduced rank, and not
%   by a little: on Gr(2,40) with 30 samples, r = 2 flagged 0 shapes past pi/4
%   while 8 were genuinely beyond it (exact by r = 20 of 80).  To REPORT
%   exceedance rather than prune, call with 'cut', false and read DIST.
%
%   CUT THRESHOLD (pi/4).  The default pi/4 is the *convexity radius* of
%   Gr(p,n) under the Frobenius metric -- i.e. half the injectivity
%   radius.  It is the conservative bound that guarantees uniqueness of
%   the Karcher/Frechet mean and a well-behaved tangent-space (normal-
%   coordinate) linearization, which is what PGA relies on.  The geodesic
%   distance used here is the Frobenius norm of the principal-angle
%   vector, sqrt(sum theta_i^2), with theta_i in [0, pi/2] (see Gr_log:
%   the tangent's singular values are atan(.) of the principal angles).
%   This threshold MAY be loosened to the *injectivity radius* pi/2 -- the
%   actual cut locus, where the geodesic to the mean (the log map) first
%   becomes non-unique -- if Frechet-mean uniqueness and linearization
%   fidelity are not required for the downstream use.  Past pi/4 the log
%   map is still single-valued (out to pi/2) but the tangent-space
%   approximation degrades and the mean is no longer provably unique.
%   Refs: injectivity radius / cut locus -- Bendokat, Zimmermann & Absil,
%   "A Grassmann Manifold Handbook" (arXiv:2011.13699), sec. 5; convexity
%   radius -- Dibble, "The convexity radius of a Riemannian manifold"
%   (arXiv:1412.0341).
%
%   Name-Value Parameters:
%     'cut'  - Logical flag for iterative cut-locus removal (default false).
%
%   Inputs (p = embedding dimension: 2 for planar, 3 for space curves):
%     X0        - Intrinsic mean shape (n x p).
%     X_or_SST  - 3-D shape array (n x p x N), OR an SST struct whose
%                 .Xstnd field is the shape array.
%     r         - Number of principal components to retain.
%     sampleIdx - (optional positional) Logical/index vector selecting
%                 samples for the SVD.
%
%   Outputs (always):
%     Ur    - Principal directions (p*n x r; = 2n for planar).
%     Sigma - Singular value matrix.
%     T     - Normal coordinates (r x N_remaining).
%
%   Additional outputs (when second argument is an SST struct):
%     SST   - The (possibly pruned) SST struct.
%     X0    - Intrinsic mean after any outlier removal.
%
%   Additional output (both modes, always last):
%     dist  - Exact geodesic distance from the mean (N_remaining x 1).
%
%   Examples:
%     % Raw array, standard PGA:
%     [Ur, Sigma, T] = Gr_PGA(X0, X, r);
%     [Ur, Sigma, T] = Gr_PGA(X0, X, r, idx);
%
%     % SST input, single call handles both cut and no-cut:
%     [U_r, Sigma, T, SST, X0] = Gr_PGA(X0, SST, r, 'cut', CUT);
%
%   See also:
%     Gr_intrinsicmean, Gr_logmod, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% Detect input type
is_sst = isstruct(X_or_SST);
if is_sst
    SST   = X_or_SST;
    Xdata = SST.Xstnd;
else
    Xdata = X_or_SST;
end

%% Parse optional arguments
[i_PGA, do_cut] = parse_args(varargin{:});

n = size(Xdata, 1);
N = size(Xdata, 3);

if isempty(i_PGA)
    i_PGA = true(N, 1);
    disp(['Compute PGA with all ', num2str(N), ' samples...'])
else
    disp(['Compute PGA with ', num2str(sum(i_PGA)), ' user-specified samples...'])
end

%% Single-pass PGA
[Ur, Sigma, T, dist] = pga_core(X0, Xdata, r, i_PGA);

%% Cut-locus iteration
if do_cut
    % pi/4 = convexity radius (= injectivity_radius/2); may be loosened to
    % the injectivity radius pi/2 with justification -- see header.
    %
    % The criterion is the TRUE geodesic distance dist = ||Delta||_F, not the
    % projected norm sqrt(sum(T.^2)).  T keeps only the r retained directions,
    % so the projected norm under-reports distance-from-mean and this loop
    % under-prunes at reduced rank -- at small r it can remove nothing while a
    % quarter of the ensemble sits past the convexity radius, making the
    % Karcher-uniqueness guarantee silently conditional on r.
    i_cut = (dist >= pi/4);
    Ncut  = 0;
    N0    = N;

    while sum(i_cut) > 0
        disp(['Removing ', num2str(sum(i_cut)), ' shapes beyond cut locus...']);
        Ncut = Ncut + sum(i_cut);
        keep = ~i_cut;
        if sum(keep) < 3
            error('Gr_PGA:cutTooFew', ...
                  ['Cut-locus removal would leave fewer than 3 shapes (%d of %d); ' ...
                   'the intrinsic mean and PGA are not meaningful on that few. ' ...
                   'Loosen the threshold toward the injectivity radius pi/2, or ' ...
                   'inspect the ensemble.'], sum(keep), N0);
        end

        % prune working shape array
        Xdata = Xdata(:,:,keep);

        % prune SST fields if struct was provided
        if is_sst
            SST = sst_subset(SST, keep);
        end

        % recompute intrinsic mean
        X0    = Gr_intrinsicmean(Xdata);
        N_rem = size(Xdata, 3);

        % keep the rank within what the survivors support: N - 1 modes, the
        % rule Python's Gr_PGA uses, so the two prune and refit alike
        r_adj = min(r, N_rem - 1);
        if r_adj < r
            disp(['Note: r = ', num2str(r), ' exceeds N - 1 = ', ...
                   num2str(N_rem - 1), ' after removal; using r = ', num2str(r_adj)]);
        end

        disp('Recomputing Gr(n,2) PGA...')
        [Ur, Sigma, T, dist] = pga_core(X0, Xdata, r_adj, true(N_rem, 1));

        i_cut = (dist >= pi/4);   % convexity radius, true distance; see header
    end

    if Ncut > 0
        disp(['Cut locus removal complete. Removed ', num2str(Ncut), ...
              ' shapes, ', num2str(size(Xdata,3)), ' remain.']);
    end
end

%% Pack additional outputs
% DIST is appended LAST in both modes so the documented signatures
% [Ur,Sigma,T] and [Ur,Sigma,T,SST,X0] keep their positions.  Trailing
% outputs a caller does not request are simply not returned.
if is_sst
    extras = {SST, X0, dist};
else
    extras = {dist};
end
varargout = extras(1:min(numel(extras), max(0, nargout - 3)));

end % Gr_PGA


% =========================================================================
%  LOCAL FUNCTIONS
% =========================================================================

function [Ur, Sigma, T, dist] = pga_core(X0, X, r, i_PGA)
%PGA_CORE  Single-pass tangent-space PGA.
    n = size(X, 1);
    p = size(X, 2);   % embedding dimension (2 for planar, 3 for space curves)
    N = size(X, 3);

    Delta = zeros(p*n, N);
    for i = 1:N
        Delta(:,i) = reshape(Gr_logmod(X0, X(:,:,i)), p*n, 1);
    end

    [U, Sigma] = svd(Delta(:,i_PGA) / sqrt(sum(i_PGA) - 1), 0);
    Ur = U(:, 1:r);
    T  = Ur' * Delta;

    % Exact geodesic distance from the mean: the Frobenius norm of the full
    % log map, NOT sqrt(sum(T.^2)).  T = Ur'*Delta discards everything outside
    % span(Ur), so the projected norm underestimates distance-from-mean at
    % reduced rank.  sqrt(sum(.^2,1)) rather than vecnorm for Octave 10.3.
    dist = sqrt(sum(Delta.^2, 1))';                     % N x 1
end


function [i_PGA, do_cut] = parse_args(varargin)
%PARSE_ARGS  Separate positional sampleIdx from name-value 'cut' flag.
    i_PGA  = [];
    do_cut = false;
    k = 1;
    while k <= numel(varargin)
        arg = varargin{k};
        if ischar(arg) || isstring(arg)
            if strcmpi(arg, 'cut')
                if k < numel(varargin)
                    do_cut = logical(varargin{k+1});
                    k = k + 2; continue
                else
                    error('Gr_PGA:missingValue', '''cut'' requires a true/false value.');
                end
            else
                error('Gr_PGA:unknownParam', 'Unknown parameter: %s', char(arg));
            end
        else
            i_PGA = arg;
        end
        k = k + 1;
    end
end
