function [Ur, Sigma, T, PGA] = SPD_PGA(X0,X,r,varargin)
%SPD_PGA  Principal Geodesic Analysis on the SPD manifold.
%
%   [UR, SIGMA, T, PGA] = SPD_PGA(X0, X, R) performs tangent-space PGA on
%   the set of SPD matrices X centered at the mean X0, retaining R
%   principal directions.
%   [UR, SIGMA, T, PGA] = SPD_PGA(X0, X, R, SAMPLEMASK) uses only the
%   samples indicated by SAMPLEMASK for the SVD computation.
%
%   Inputs:
%     X0         - Base SPD matrix (n x n).
%     X          - 3-D array of SPD matrices (n x n x N).
%     r          - Number of principal geodesic directions to retain.
%     sampleMask - (optional) Logical vector selecting samples for PGA.
%
%   Outputs:
%     Ur    - Matrix whose columns are the principal directions
%             (n*(n+1)/2 x r).
%     Sigma - Singular values associated with each direction (r x 1).
%     T     - Normal coordinates of the data in the reduced tangent space
%             (r x N).
%     PGA   - Scaled PGA matrix used for reconstruction.
%
%   Notes:
%     The coordinates are normal coordinates at X0 for the affine-invariant
%     metric.  Each sample's tangent vector is whitened by the symmetric
%     X0^(-1/2), giving logm(X0^(-1/2)*X_i*X0^(-1/2)), and vectorized
%     isometrically by spd_svec.  That map is an isometry from the tangent
%     space at X0 onto Euclidean space, so with every direction kept
%     (r = n*(n+1)/2) the norm of a sample's coordinates is its geodesic
%     distance from X0, which is what dist_SPD returns.  The symmetric root
%     makes the frame canonical: it does not depend on the sign conventions
%     of an eigen- or singular-value solver.
%
%   Example:
%     [Ur, Sigma, T, PGA] = SPD_PGA(X0, X, 3);
%
%   See also:
%     SPD_intrinsicmean, SPD_log, spd_svec, dist_SPD
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% data assumed to be reparameterized to consistent number of landmarks
n = size(X,1); N = size(X,3);

if ~isempty(varargin) % use specified samples
    i_PGA = varargin{1};
    disp(['Compute PGA with ',num2str(sum(i_PGA)),' user specified samples...'])
else % use all samples
    i_PGA = true(N,1);
    disp(['Compute PGA with all ',num2str(N),' samples...'])
end

%% PGA
% normal coordinates at X0: whiten, take the matrix log, vectorize
% isometrically
[U0, L0] = svd((X0 + X0')/2);
isq = U0*diag(1./sqrt(diag(L0)))*U0';     % X0^(-1/2), symmetric
Delta = zeros(n + (n^2 - n)/2 ,N);
parfor i=1:N
    Z = isq*X(:,:,i)*isq;
    Z = (Z + Z')/2;
    [Q, E] = eig(Z);
    Delta(:,i) = spd_svec(Q*diag(log(diag(E)))*Q');
end
% return
PGA = 1/sqrt(sum(i_PGA)-1)*Delta(:,i_PGA);

% compute SVD
[U, Sigma] = svd(PGA, 0);
% compute reduced basis in central tangent space
Ur = U(:,1:r);
% compute normal coordinates
T = Ur'*Delta;
