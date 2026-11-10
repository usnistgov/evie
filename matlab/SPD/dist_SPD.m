function d = dist_SPD(P,D)
%DIST_SPD  Affine-invariant Riemannian distance from a reference SPD matrix to an array of SPD matrices.
%
%   D = DIST_SPD(P, D) computes the affine-invariant distance between the
%   reference SPD matrix P and each of the N SPD matrices stacked in the
%   third dimension of D:
%
%       d(P, Q) = norm(logm(P^(-1/2) * Q * P^(-1/2)), 'fro')
%               = sqrt(sum(log(lambda).^2)),
%
%   with lambda the eigenvalues of P^(-1/2)*Q*P^(-1/2).  This is the metric
%   SPD_log and SPD_exp are built on.  It is invariant under any congruence
%   Q -> A*Q*A' applied to both arguments, so it needs no base point and no
%   chart.  The value returned is the distance, not its square.
%
%   Inputs:
%     P - Reference SPD matrix (n x n).
%     D - 3-D array of SPD matrices (n x n x N).
%
%   Outputs:
%     d - Column vector of distances (N x 1).
%
%   Example:
%     d = dist_SPD(eye(2), diag([exp(2) 1]));   % d = 2
%
%   See also:
%     SPD_log, SPD_exp, sst_pdist
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

n = size(D,1);
N = size(D,3);

% Whiten by P once: Y = Ginv*D*Ginv' has the eigenvalues of P^(-1/2)*D*P^(-1/2).
% Standard svd (Octave may not support the 'vector' option).
[U, Lambda_mat, ~] = svd(P);
Ginv = diag(1./sqrt(diag(Lambda_mat))) * U';

d = zeros(N,1);
for i=1:N
    Y = Ginv*reshape(D(:,:,i),n,n)*Ginv';
    lam = eig((Y + Y')/2);
    if any(lam <= 0)
        error('dist_SPD:notSPD', 'D(:,:,%d) is not positive definite.', i);
    end
    d(i) = sqrt(sum(log(lam).^2));
end
