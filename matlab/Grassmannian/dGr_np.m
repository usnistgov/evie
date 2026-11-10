function d = dGr_np(P1,P2)
%DGR_NP  Geodesic distance between two points on the Grassmannian.
%
%   D = DGR_NP(P1, P2) computes the geodesic distance between P1 and P2
%   from the principal angles between the two subspaces.  Both inputs must
%   satisfy the orthonormality condition P'*P / p == I.
%
%   Inputs:
%     P1 - First point (matrix) on the Grassmannian.
%     P2 - Second point (matrix) on the Grassmannian.
%
%   Outputs:
%     d  - Scalar geodesic distance between P1 and P2.
%
%   Example:
%     d = dGr_np(P1, P2);
%
%   See also:
%     Gr_log, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% get dimensions (must be identical for P2)
p = size(P1,2);

% check if P1 and P2 are element of the Grassmannian
if abs(sum(diag(P1'*P1))/p - 1) >= 1e-8
    disp('WARNING: First input does not constitute an element of the Grassmannian')
elseif abs(sum(diag(P2'*P2))/p - 1) >= 1e-8
    disp('WARNING: Second input does not constitute an element of the Grassmannian')
end

% compute principal angles between subspaces
D = svd(P1'*P2,0);
theta = acos(D);

d = sqrt(sum(real(theta).^2));
