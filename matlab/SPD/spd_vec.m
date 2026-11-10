function vec = spd_vec(P)
%SPD_VEC  Vectorize a symmetric matrix by extracting upper-triangular elements.
%
%   VEC = SPD_VEC(P) extracts the upper-triangular entries of the symmetric
%   matrix P (including the diagonal) into a column vector, stacking them
%   column-wise.
%
%   Inputs:
%     P   - Symmetric matrix (n x n).
%
%   Outputs:
%     vec - Column vector of length n*(n+1)/2 containing the
%           upper-triangular elements of P stacked column-wise.
%
%   Example:
%     vec = spd_vec(A);
%
%   See also:
%     spd_vecinv
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

n = size(P,2);
k=0; vec = zeros(n*(n+1)/2,1);
for i=1:n
    vec(1+k:i+k) = P(1:i,i);
    k = k + i;
end
