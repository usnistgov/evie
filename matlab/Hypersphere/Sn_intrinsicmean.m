function [p0] = Sn_intrinsicmean(P)
%SN_INTRINSICMEAN  Compute the intrinsic (Karcher) mean on the hypersphere.
%
%   P0 = SN_INTRINSICMEAN(P) computes the Karcher mean of the set of
%   points P on S^n using the iterative algorithm of Fletcher et al.
%
%   Inputs:
%     P  - Matrix of points on the hypersphere (N x d, each row has
%          unit norm).
%
%   Outputs:
%     p0 - Intrinsic mean point on the hypersphere (row vector,
%          norm(p0) = 1).
%
%   Example:
%     p0 = Sn_intrinsicmean(P);
%
%   See also:
%     Sn_log, Sn_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% number of data points
N = size(P,1);

%% compute Karcher mean of affine-standardized shapes
disp('Computing Karcher mean...')
disp('-----||V||_f History-----')

% initialize
p0  = P(1,:);
% Fletcher et al. (Algorithm 1)
iter = 1; v = ones(1,3);
tic;
while norm(v) > 1e-8 && iter < 1e5
    if iter == 1
    	v = 1/(N-1)*sum(Sn_log(p0,P(2:end,:)),1);
    else
        v = 1/N*sum(Sn_log(p0,P),1);
    end
    p0 = Sn_exp(1,p0,v);

    disp(['||v||_2 = ',num2str(norm(v,2)),' ... ',num2str(toc),' sec.']);
    iter = iter + 1;
end

if iter == 1e5
    disp(['WARNING: Max iterations reached. Tangent norm = ',num2str(norm(v,2))])
end
