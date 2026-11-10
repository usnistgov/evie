function [H,U,S,V] = Gr_log(X,Y)
%GR_LOG  Compute the logarithm map on the Grassmannian.
%
%   [H, U, S, V] = GR_LOG(X, Y) computes the tangent vector at X pointing
%   towards Y on the Grassmannian, along with the SVD components of the
%   intermediate projection matrix.
%
%   Inputs:
%     X - Base point on the Grassmannian (matrix).
%     Y - Target point on the Grassmannian (matrix).
%
%   Outputs:
%     H - Tangent vector at X pointing towards Y.
%     U - Left singular vectors of the intermediate matrix.
%     S - Singular values of the intermediate matrix.
%     V - Right singular vectors of the intermediate matrix.
%
%   Example:
%     [H, U, S, V] = Gr_log(X, Y);
%
%   See also:
%     Gr_exp, Gr_logmod
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Wang et al.
Proj = eye(size(X,1)) - X*X';
Delta = (Proj*Y) / (X'*Y);
[U,S,V] = svd(Delta,'econ');
H = U*diag(atan(diag(S)))*V';

% Rentmeesters et al., Gallivan et al., Shrivastava et al.
% [W1,W2,~,C,~] = gsvd(X'*Y,Y - X*X'*Y,0);
% A = W2(1:n-p,:)*diag(acos(diag(C)))*W1';
% B = [zeros(p,p) -A';A zeros(n-p,n-p)];
