function Y = Gr_exp(t,X,H)
%GR_EXP  Compute the exponential map on the Grassmannian.
%
%   Y = GR_EXP(T, X, H) returns the point on the Grassmannian reached by
%   moving from X in the direction H for a geodesic distance of T.
%
%   Inputs:
%     t - Scalar step size along the geodesic.
%     X - Base point on the Grassmannian (matrix).
%     H - Tangent vector at X (matrix) defining the direction.
%
%   Outputs:
%     Y - Point on the Grassmannian reached after moving distance t along
%         H from X.
%
%   Example:
%     Y = Gr_exp(0.5, X, H);
%
%   See also:
%     Gr_log, Gr_logmod
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% SVD of tangent vector
[U,S,V] = svd(H,'econ');

% Consistent between Edelman et al. and Wang et al. (seems to contrast
% Rentmeesters et al., looks like a typo bullet 2., pp. 3840)
% Y = X*V*diag(cos(t*diag(S)))*V' + U*diag(sin(t*diag(S)))*V';
Y = [X*V U]*[ diag(cos(t*diag(S))); diag(sin(t*diag(S))) ]*V';

% attempting to fix issues with reflection
% [~,R] = procrustes_match(X,Y);
% if det(R) < 0
%     Y = Y*R;
% end
