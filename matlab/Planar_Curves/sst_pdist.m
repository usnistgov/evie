function [dGr, dSPD, dProd] = sst_pdist(SSTA, SSTB, weights)
%SST_PDIST  Chart-free pairwise distances between the SST points of two ensembles.
%
%   [DGR, DSPD, DPROD] = SST_PDIST(SSTA, SSTB) returns the geodesic distance
%   from every curve of SSTA (rows) to every curve of SSTB (columns), factor
%   by factor, with no mean, no PGA basis and no normal coordinates in
%   between:
%
%     dGr   - principal angles between the spans of the standardized shapes
%             (as dGr_np),
%     dSPD  - the affine-invariant distance between the scaling matrices
%             (as dist_SPD),
%     dProd - sqrt(a*dGr.^2 + b*dSPD.^2), the product metric with factor
%             weights [a b].
%
%   SST_PDIST(SSTA) or SST_PDIST(SSTA, []) compares SSTA with itself; the
%   result is then symmetric with an exactly zero diagonal.
%
%   SST_PDIST(SSTA, SSTB, [a b]) weights the two factors.  Default [1 1].
%   The radius form SST.dProd from sst_tPCA balances its factors by their
%   largest values, which is the same product with a = 1/max(dGr)^2 and
%   b = 1/max(dSPD)^2.
%
%   Inputs:
%     SSTA, SSTB - Structs with fields .Xstnd (n_re-by-d-by-N) and .P
%                  (d-by-d-by-N), e.g. from SRQD or sst_tPCA.  They must share
%                  n_re and d, and come from SRQD runs with the SAME reference
%                  shape (sst_tPCA's SST1 and SST2 do): the reference fixes
%                  each curve's landmark correspondence.
%     weights    - [a b], non-negative, not both zero.  Default [1 1].
%
%   Outputs:
%     dGr, dSPD, dProd - N_A-by-N_B matrices.
%
%   Notes:
%     - Xstnd is orthonormalized (economy QR) first, so any full-rank
%       representative of a span gives the same distance.
%     - dGr is the FULL geodesic distance.  SST.dGr is a rank-r model radius
%       from the mean; the two agree only at full PGA rank.
%     - A mix of closed and open curves (.clsd_cond) is refused: they get
%       distinct charts.
%     - Angles below about 1e-8 are not resolved (acos is ill-conditioned
%       near 1).
%     - Cost is N_A*N_B small SVDs; for large ensembles pass a block of SSTA
%       at a time (sst_subset).
%
%   Example:
%     SST = SRQD(curves, 500, 'periodic');
%     [dGr, dSPD, dProd] = sst_pdist(SST);
%
%   See also:
%     dGr_np, dist_SPD, sst_tPCA, sst_subset
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

same = nargin < 2 || isempty(SSTB);
if same
    SSTB = SSTA;
end
if nargin < 3 || isempty(weights)
    weights = [1 1];
end
if numel(weights) ~= 2 || any(~isfinite(weights)) || any(weights < 0) || sum(weights) == 0
    error('sst_pdist:weights', 'weights must be [a b], finite, non-negative, not both zero.');
end

[n_re, d, NA] = size(SSTA.Xstnd);
NB = size(SSTB.Xstnd, 3);
if size(SSTB.Xstnd, 1) ~= n_re || size(SSTB.Xstnd, 2) ~= d
    error('sst_pdist:shape', 'SSTA and SSTB must share n_re and d.');
end
if isfield(SSTA, 'clsd_cond') && isfield(SSTB, 'clsd_cond') && ...
        logical(SSTA.clsd_cond) ~= logical(SSTB.clsd_cond)
    error('sst_pdist:closure', ...
          'SSTA and SSTB mix closed and open curves; they get distinct charts.');
end

% ---- Grassmannian: principal angles between orthonormal bases ------------
QA = zeros(n_re, d, NA); QB = zeros(n_re, d, NB);
for i = 1:NA
    [QA(:,:,i), ~] = qr(SSTA.Xstnd(:,:,i), 0);
end
for j = 1:NB
    [QB(:,:,j), ~] = qr(SSTB.Xstnd(:,:,j), 0);
end
QB2 = reshape(QB, n_re, d*NB);             % [QB(:,:,1) QB(:,:,2) ...]
dGr = zeros(NA, NB);
for i = 1:NA
    C = QA(:,:,i)' * QB2;                  % d-by-(d*NB), one product per row
    for j = 1:NB
        s = svd(C(:, (j-1)*d+1:j*d));
        dGr(i,j) = sqrt(sum(real(acos(min(s, 1))).^2));
    end
end

% ---- SPD: affine-invariant distance, one reference row at a time --------
dSPD = zeros(NA, NB);
for i = 1:NA
    dSPD(i,:) = dist_SPD(SSTA.P(:,:,i), SSTB.P)';
end

if same
    % Symmetric by definition; remove rounding asymmetry and the acos floor
    % on the diagonal.
    dGr = (dGr + dGr')/2;   dGr(1:NA+1:end) = 0;
    dSPD = (dSPD + dSPD')/2; dSPD(1:NA+1:end) = 0;
end

dProd = sqrt(weights(1)*dGr.^2 + weights(2)*dSPD.^2);
end
