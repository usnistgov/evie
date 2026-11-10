function S = SPD_log(P,D)
%SPD_LOG  Logarithm map on the SPD manifold.
%
%   S = SPD_LOG(P, D) computes the tangent vector at P pointing towards D
%   on the symmetric positive definite manifold.
%
%   Inputs:
%     P - Base SPD matrix (n x n).
%     D - Target SPD matrix (n x n).
%
%   Outputs:
%     S - Tangent vector at P pointing towards D (n x n symmetric matrix).
%
%   Example:
%     S = SPD_log(P, D);
%
%   See also:
%     SPD_exp, dist_SPD
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Use standard svd (Octave may not support 'vector' option properly)
[U, Lambda_mat, ~] = svd(P);
Lambda = diag(Lambda_mat);  % Extract diagonal as vector
G = U * diag(sqrt(Lambda));

Ginv = diag(1./sqrt(Lambda)) * U';
Y = Ginv*D*Ginv'; % Y = (G \ D) / G';

% force symmetry
Y = 0.5*(Y+Y');

% Use standard svd (Octave may not support 'vector' option properly)
[V, Sigma_mat, ~] = svd(Y);
Sigma = diag(Sigma_mat);  % Extract diagonal as vector

S0 = (G*V) * diag(log(Sigma)) * (G*V)';

% force symmetry
S = 0.5*(S0 + S0');
