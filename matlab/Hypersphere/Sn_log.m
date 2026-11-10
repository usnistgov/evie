function V = Sn_log(p,Q)
%SN_LOG  Logarithm map on the hypersphere S^n.
%
%   V = SN_LOG(P, Q) computes the tangent vectors at base point P
%   pointing towards each row of Q on the hypersphere.
%
%   Inputs:
%     p - Base point on the hypersphere (row vector, norm(p) = 1).
%     Q - Matrix of points on the hypersphere (N x d, each row has
%         unit norm).
%
%   Outputs:
%     V - Tangent vectors at p pointing towards each point in Q
%         (N x d).
%
%   Example:
%     V = Sn_log(p, Q);
%
%   See also:
%     Sn_exp, Sn_intrinsicmean
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% assmes horizontal base point p and Q shaped (amount-of-data, dimension)
dims = size(p);
if dims(1) > dims(2)
    p = p';
end

V = acos(Q*p').*(Q - Q*p'.*repmat(p,size(Q,1),1))./sqrt(sum((Q - Q*p'.*repmat(p,size(Q,1),1)).^2,2));
