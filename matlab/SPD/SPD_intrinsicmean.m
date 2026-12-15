function [P0] = SPD_intrinsicmean(X,varargin)
%SPD_INTRINSICMEAN  Compute the intrinsic (Karcher) mean of SPD matrices.
%
%   P0 = SPD_INTRINSICMEAN(X) computes the Karcher mean of the set of
%   SPD matrices in X using iterative log/exp map updates.
%   P0 = SPD_INTRINSICMEAN(X, TOL) uses convergence tolerance TOL.
%
%   Inputs:
%     X   - 3-D array of SPD matrices (n x n x N).
%     tol - (optional) Convergence tolerance (default 1e-8).
%
%   Outputs:
%     P0  - SPD matrix representing the intrinsic mean.
%
%   Example:
%     P0 = SPD_intrinsicmean(X);
%
%   See also:
%     SPD_log, SPD_exp, SPD_PGA
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% addpaths
%addpath ./Grassmannian/;

% data assumed to be reparameterized to consistent number of landmarks
n = size(X,1); N = size(X,3);

%% compute Karcher mean of affine-standardized shapes
% initialize
P0 = eye(n);

% preallocate (V is a loop-entry sentinel; overwritten with an n-by-n tangent)
V = ones(n,n); Log_X = zeros(n,n,N); iter = 0;

disp('Computing Karcher mean...')
disp('-----||V||_g History-----')

if ~isempty(varargin)
    tol = varargin{1};
else
    tol = 1e-8;
end

while norm(V,'fro') >= tol && iter <= 100
    tic;
    % compute inverse exponential maps
    parfor i=1:N
        Log_X(:,:,i) = SPD_log(P0,X(:,:,i));
    end
    % compupte the average
    V = 1/N*sum(Log_X,3);
    % force symmetry
    V = 0.5*(V + V');
    % step
    P0 = SPD_exp(1,P0,V);

    disp(['||V||_g = ',num2str(norm(V,'fro')),' ... ',num2str(toc),' sec.']);
    iter = iter + 1;
end

if iter-1 == 1000
    disp('WARNING: max iterations reached.')
end
