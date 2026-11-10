function P = spd_vecinv(p)
%SPD_VECINV  Reconstruct a symmetric matrix from its vectorized form.
%
%   P = SPD_VECINV(P) reconstructs the full n x n symmetric
%   positive-definite matrix from the column vector p produced by spd_vec.
%   The vector length is used to infer n.
%
%   Inputs:
%     p   - Column vector containing the upper-triangular elements of an
%           SPD matrix in the order produced by spd_vec.  The length must
%           correspond to an n x n symmetric matrix, where n is inferred
%           from the vector size.
%
%   Outputs:
%     P   - Reconstructed n x n symmetric positive-definite matrix.
%
%   Example:
%     A = [4 1 2; 1 3 0; 2 0 5];
%     p = spd_vec(A);
%     P = spd_vecinv(p);
%     assert(isequal(P, A), 'Reconstruction failed');
%
%   See also:
%     spd_vec
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% compute matrix dimension
n = ceil(max(roots([0.5,0.5,-length(p)])));
% assign diagonal entries
i_d = logical(spd_vec(eye(n)));
D = diag(p(i_d));
% collect off-diagonal entries
OD = p(~i_d);

% assign off-diagonal entries
P = zeros(n,n); k = 1;
for i=2:n
    for j=1:i-1
        P(j,i) = OD(k);
        k=k+1;
    end
end
P = (P + P') + D;
