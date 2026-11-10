function [H, Y] = Gr_logmod(X,Y)
%GR_LOGMOD  Modified logarithm map with Procrustes alignment.
%
%   [H, Y] = GR_LOGMOD(X, Y) first aligns Y to X via Procrustes matching,
%   then computes the tangent vector at X pointing towards the aligned Y.
%
%   Inputs:
%     X - Base point on the Grassmannian (matrix).
%     Y - Target point on the Grassmannian (matrix).
%
%   Outputs:
%     H - Tangent vector at X after alignment.
%     Y - Aligned version of the target point.
%
%   Example:
%     [H, Y_aligned] = Gr_logmod(X, Y);
%
%   See also:
%     Gr_log, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Procrutes match
[Psi, ~, R] = svd(Y'*X,'econ');
Rot = Psi*R'; % rotation and reflection
Y = Y*Rot;

% or use custom implementation
[Y, ~] = procrustes_match(Y,X);
% [~,Y] = procrustes(X,Y,"reflection",false);

% if det(Rot) < 0
%     Y = Y*Rot;
    % Wang et al.
%     Proj = eye(size(X,1)) - X*X';
%     Delta = (Proj*Y) / (X'*Y);
%     [U,S,V] = svd(Delta,'econ');
%     H = U*diag(atan(diag(S)))*V';
% else
    % Projection to horizontal space
    Proj = (eye(size(X,1)) - X*X');
    Delta = Proj*Y;
    [U, S, V] = svd(Delta,'econ');
    H = U*diag(asin(diag(S)))*V';
% end


