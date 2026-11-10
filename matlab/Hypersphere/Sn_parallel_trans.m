function UT = Sn_parallel_trans(t,p,v,U)
%SN_PARALLEL_TRANS  Parallel transport of tangent vectors on the hypersphere.
%
%   UT = SN_PARALLEL_TRANS(T, P, V, U) transports the tangent vectors U
%   at base point P along the geodesic defined by direction V for a
%   distance T, following the formula used in the Geomstats library.
%
%   Inputs:
%     t - Scalar distance along the geodesic.
%     p - Base point on the hypersphere (row vector, norm(p) = 1).
%     v - Tangent direction at p (row vector, p*v' = 0).
%     U - Matrix of tangent vectors at p to be transported (m x d,
%         each row lies in the tangent space at p).
%
%   Outputs:
%     UT - Transported tangent vectors at the end point of the
%          geodesic.
%
%   Notes:
%     - Reference: Geomstats, "HypersphereMetric.parallel_transport".
%
%   Example:
%     UT = Sn_parallel_trans(1, p, v, U);
%
%   See also:
%     Sn_exp, Sn_log
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% assmes vertical base point p
dims = size(p);
if dims(1) < dims(2)
    p = p';
end
% and assumes vertical direction v
dims = size(v);
if dims(1) < dims(2)
    v = v';
end

% compute angle
theta = norm(v,2);
if theta == 0
    eps = 1;
else
    eps = theta;
end

% normalized direction
v = v/eps;
% dimension
m = length(p);
% transport
UT = U*(eye(m) - v*v') + cos(t*theta)*(U*(v*v')) - sin(t*theta)*(U*v*p');
