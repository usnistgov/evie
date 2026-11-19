function [XR, R] = procrustes_match(X,Y)
%PROCRUSTES_MATCH  Orthogonal Procrustes alignment of X to Y.
%
%   [XR, R] = PROCRUSTES_MATCH(X, Y) finds the orthogonal matrix R that
%   minimizes the Frobenius norm ||X*R - Y||_F and returns the rotated
%   matrix XR = X*R together with R itself.  No scaling or translation is
%   applied; only rotation and reflection are permitted.
%
%   Inputs:
%     X     - n-by-m matrix to be rotated.
%     Y     - n-by-m reference matrix (same size as X).
%
%   Outputs:
%     XR    - n-by-m matrix X after optimal orthogonal alignment to Y.
%     R     - m-by-m orthogonal matrix (R'*R = eye(m)) such that XR = X*R.
%
%   Notes:
%     - The solution is obtained via the thin SVD of X'*Y: if
%       [U,~,V] = svd(X'*Y) then R = U*V'.
%     - This is the classic orthogonal Procrustes solution (no scaling).
%
%   Example:
%     X = randn(50, 2);
%     R0 = [cos(0.3) -sin(0.3); sin(0.3) cos(0.3)];
%     Y  = X * R0;
%     [XR, R] = procrustes_match(X, Y);
%
%   See also:
%     cycl_procrustes
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

[U,~,V] = svd(X'*Y);

R = U*V';
XR = X*R;
