function [xi , wi] = GaussNodesandWeights(n)
%GAUSSNODESANDWEIGHTS  Compute Gauss-Legendre quadrature nodes and weights on [-1,1].
%
%   [XI, WI] = GAUSSNODESANDWEIGHTS(N) returns the N-point Gauss-Legendre
%   nodes XI and corresponding weights WI for integration on the interval
%   [-1,1].  The rule is exact for polynomials of degree up to 2*N-1.
%
%   Inputs:
%     n     - Number of quadrature nodes (positive integer).
%
%   Outputs:
%     xi    - Column vector (N-by-1) of quadrature nodes.
%     wi    - Column vector (N-by-1) of quadrature weights.
%
%   Notes:
%     - The implementation follows the algorithm described by Nick Fisher
%       (Dec 2023) using the symmetric tridiagonal Jacobi matrix.
%     - Nodes are the eigenvalues of the Jacobi matrix; weights are derived
%       from the first component of the normalized eigenvectors.
%
%   Example:
%     [x, w] = GaussNodesandWeights(5);
%     I = sum(w .* sin(x));
%
%   See also:
%     GaussNodesandWeights_Int, planar_reparam
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% Build the Toeplitz matrix
beta_n = (1:n-1)./sqrt(4*(1:n-1).^2 -1);
T_n  = diag(beta_n,1) + diag(beta_n,-1);

% compute eigenspace
[V, D] = eig(T_n);
xi = diag(D);
wi = 2*V(1,:)'.^2;
