function [Xla,Xpol,M,b,P,evals] = affine_trans(X,w)
%AFFINE_TRANS  Compute affine standardization of a landmark set.
%
%   [XLA,XPOL,M,B,P,EVALS] = AFFINE_TRANS(X) uses uniform weights (1/n).
%
%   [XLA,XPOL,M,B,P,EVALS] = AFFINE_TRANS(X, W) uses a custom weight
%   vector W (n-by-1, summing to 1) for weighted centroid and SVD.
%
%   Inputs:
%     X - n-by-m numeric array of landmark coordinates.
%     w - (Optional) n-by-1 weight vector summing to 1.
%         Default: (1/n)*ones(n,1) (uniform).
%
%   Outputs:
%     Xla   - Landmarks after linear-affine (LA) standardization.
%     Xpol  - Landmarks after polar decomposition standardization.
%     M     - Linear-affine transformation matrix.
%     b     - Weighted center of mass (1-by-m vector).
%     P     - Polar decomposition matrix.
%     evals - Singular values of the (weighted) centered data.
%
%   Notes:
%     - affine_trans(X) is identical to affine_trans(X, (1/n)*ones(n,1)).
%     - The weighted SVD computes svd(diag(sqrt(w)) * (X - b)) to
%       incorporate quadrature weights into the covariance structure.
%     - Implements the standardization from "Separable Shape Tensors..."
%       (Grey, 2022), following Bryner's 2D affine and projective spaces.
%
%   Example:
%     X = randn(50,2);
%     [~, ~, ~, ~, P, evals] = affine_trans(X);
%     % Weighted version (should be identical for uniform weights):
%     [~, ~, ~, ~, Pw, evalw] = affine_trans(X, (1/50)*ones(50,1));
%
%   See also:
%     SRQD, cycl_procrustes
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% number of landmarks and ambient dimension
n = size(X,1);
p = size(X,2);

% default: uniform weights
if nargin < 2 || isempty(w)
    w = (1/n) * ones(n,1);
end

% weighted centroid
b = w' * X;
BX = repmat(b, n, 1);

% weighted SVD: svd(sqrt(n*W) * (X - b))
% Factor sqrt(n*w_i) ensures uniform weights w=1/n give sqrt(1) = identity
% scaling, exactly recovering the unweighted SVD.  Non-uniform weights
% rescale rows relative to the uniform baseline.
Xc = X - BX;
sqrtNW = sqrt(n * w);
Xw = repmat(sqrtNW, 1, p) .* Xc;

% thin SVD of transposed weighted data
[U, Sigma, V] = svd(Xw', 0);
Sigma = Sigma(1:p,1:p); V = V(:,1:p); U = U(:,1:p);
evals = diag(Sigma);

% compute LA transformation
M = Sigma * U';
% compute polar decomposition
P = U * Sigma * U';
R = U * V';

% LA-standardize landmarks
Xla = V;
% Polar-standardize landmarks
Xpol = R';

end
