function D = SPD_exp(t,P,S)
%SPD_EXP  Exponential map on the SPD manifold.
%
%   D = SPD_EXP(T, P, S) computes the SPD matrix reached by moving from P
%   in the tangent direction S for a geodesic distance of T.
%
%   Inputs:
%     t - Scalar time parameter.
%     P - Base SPD matrix (n x n).
%     S - Tangent vector at P (n x n symmetric matrix).
%
%   Outputs:
%     D - SPD matrix resulting from the exponential map.
%
%   Example:
%     D = SPD_exp(1, P, S);
%
%   See also:
%     SPD_log, dist_SPD
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Use standard svd (Octave may not support 'vector' option properly)
[U, Lambda_mat, ~] = svd(P);
Lambda = diag(Lambda_mat);  % Extract diagonal as vector
G = U * diag(sqrt(Lambda));

Ginv = diag(1./sqrt(Lambda)) * U';
Y = Ginv*S*Ginv'; % Y = (G \ S) / G';

% force symmetry
Y = 0.5*(Y+Y');

% NOTE: using svd here can break intrinsic mean
% Use standard eig (Octave may not support 'vector' option properly)
[V, Sigma_mat] = eig(Y);
Sigma = diag(Sigma_mat);  % Extract diagonal as vector

D0 = (G*V) * t*diag(exp(Sigma)) * (G*V)';

% force symmetry
D = 0.5*(D0 + D0');
