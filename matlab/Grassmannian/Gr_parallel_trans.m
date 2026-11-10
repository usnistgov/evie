function H0 = Gr_parallel_trans(t,Y,H,Del)
%GR_PARALLEL_TRANS  Parallel transport of a tangent vector on the Grassmannian.
%
%   H0 = GR_PARALLEL_TRANS(T, Y, H, DEL) transports the tangent vector DEL
%   at Y along the geodesic defined by H for a distance T, following the
%   formula in Edelman et al. (Theorem 2.4, pp. 321).
%
%   Inputs:
%     t   - Scalar distance to translate along the geodesic.
%     Y   - Base point on the Grassmannian (matrix).
%     H   - Tangent vector at Y defining the geodesic direction (matrix).
%     Del - Tangent vector at Y to be parallel transported.
%
%   Outputs:
%     H0  - Transported tangent vector at the endpoint of the geodesic.
%
%   Example:
%     H0 = Gr_parallel_trans(0.5, Y, H, Del);
%
%   See also:
%     Gr_exp, Gr_log
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% parallel translation of "Del" along geodesic in direction "H" a distance
% "t" starting from "Y"
% Edelman et al. (Theorem 2.4, pp. 321)
n = size(H,1);
[U,S,V] = svd(H,'econ');
H0 = ([Y*V U]*[-diag(sin(diag(S)*t) ); diag( cos(diag(S)*t) )]*U' + (eye(n) - U*U') )*Del;
