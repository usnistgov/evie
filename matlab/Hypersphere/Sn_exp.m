function q = Sn_exp(t,p,v)
%SN_EXP  Exponential map on the hypersphere S^n.
%
%   Q = SN_EXP(T, P, V) moves the base point P along the geodesic
%   defined by the tangent vector V for a distance T on the hypersphere.
%
%   Inputs:
%     t - Scalar time step.
%     p - Base point on the hypersphere (column vector, norm(p) = 1).
%     v - Tangent vector at p (column vector, p'*v = 0).
%
%   Outputs:
%     q - Point on the hypersphere after moving along the geodesic
%         defined by v for distance t (i.e., norm(v)*t).
%
%   Example:
%     Y = Sn_exp(pi/2, [1;0;0], [0;1;0]);
%
%   See also:
%     Sn_log, Sn_intrinsicmean, Sn_PGA
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% utilizes vertical base point p and direction v, t horizontal time discretization
dims = size(p);
if dims(1) < dims(2)
    p = p';
end
dims = size(v);
if dims(1) < dims(2)
    v = v';
end

q = kron(p,cos(t*norm(v,2))) + kron(v,sin(t));
q = q';
