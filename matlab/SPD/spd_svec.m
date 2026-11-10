function vec = spd_svec(P)
%SPD_SVEC  Isometric vectorization of a symmetric matrix.
%
%   VEC = SPD_SVEC(P) returns the upper triangle of the symmetric matrix P
%   in the column-major order of spd_vec, with every off-diagonal entry
%   multiplied by sqrt(2).  Then spd_svec(A)'*spd_svec(B) = trace(A*B): the
%   Euclidean norm of the vector is the Frobenius norm of the matrix, which
%   spd_vec does not preserve.  Applied to a whitened tangent vector at P0
%   (see SPD_PGA), it gives normal coordinates for the affine-invariant
%   metric.
%
%   Inputs:
%     P   - Symmetric matrix (n x n).
%
%   Outputs:
%     vec - Column vector (n*(n+1)/2 x 1):
%           [P11; sqrt(2)*P12; P22; sqrt(2)*P13; sqrt(2)*P23; P33; ...].
%
%   Example:
%     norm(spd_svec(A)) - norm(A, 'fro')   % 0 up to rounding
%
%   See also:
%     spd_vec, SPD_PGA
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

n = size(P,2);
k = 0; vec = zeros(n*(n+1)/2,1);
for i=1:n
    col = P(1:i,i);
    col(1:i-1) = sqrt(2)*col(1:i-1);
    vec(1+k:i+k) = col;
    k = k + i;
end
