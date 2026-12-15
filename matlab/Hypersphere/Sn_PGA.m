function [Ur, Sigma, T] = Sn_PGA(p0,P,r)
%SN_PGA  Principal Geodesic Analysis on the hypersphere S^n.
%
%   [UR, SIGMA, T] = SN_PGA(P0, P, R) maps the data P to the tangent
%   space at the mean P0 using the logarithm map, applies SVD to the
%   centered tangent vectors, and projects onto the leading R principal
%   geodesic directions.
%
%   Inputs:
%     p0 - Reference point (mean) on the hypersphere (row vector,
%          norm(p0) = 1).
%     P  - Data matrix of points on the hypersphere (N x d or d x N).
%     r  - Number of principal geodesic components to retain.
%
%   Outputs:
%     Ur    - Matrix whose columns are the first r principal directions.
%     Sigma - Diagonal matrix of singular values associated with the
%             directions.
%     T     - Coordinates of the data in the reduced tangent space.
%
%   Example:
%     [Ur, Sigma, T] = Sn_PGA(p0, P, r);
%
%   See also:
%     Sn_log, Sn_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% data assumed to be reparameterized to consistent number of landmarks
N = size(P,2);

%% PGA
Delta = Sn_log(p0,P)';
% compute SVD
[U, Sigma] = svd(1/sqrt(N-1)*Delta, 0);
% compute reduced basis in central tangent space
Ur = U(:,1:r);
% compute normal coordinates
T = Ur'*Delta;
