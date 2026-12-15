function [X0, Vhist] = Gr_intrinsicmean(X,varargin)
%GR_INTRINSICMEAN  Compute the intrinsic (Karcher) mean on the Grassmannian.
%
%   X0 = GR_INTRINSICMEAN(X) computes the Karcher mean of the set of
%   shape matrices contained in X using iterative log/exp map updates.
%   X0 = GR_INTRINSICMEAN(X, TOL) uses convergence tolerance TOL.
%   [X0, VHIST] = GR_INTRINSICMEAN(...) also returns the per-iteration
%   mean-tangent Frobenius norm ||V||_f (the gradient-descent convergence
%   trace).  Requesting a single output leaves the result unchanged, so
%   existing callers are unaffected.
%
%   Inputs:
%     X   - 3-D array of shape matrices (n x p x N). n landmarks per
%           curve, N curves, p = embedding dimension (2 planar, 3 space).
%     tol - (optional) convergence tolerance (default 1e-8).
%
%   Outputs:
%     X0    - Intrinsic mean shape (n x p matrix).
%     Vhist - (optional) 1 x iter vector of ||V||_f per iteration.
%
%   Example:
%     X0 = Gr_intrinsicmean(X);
%     X0 = Gr_intrinsicmean(X, 1e-6);
%     [X0, Vhist] = Gr_intrinsicmean(X);   % convergence trace
%
%   See also:
%     Gr_logmod, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% addpaths
%addpath ./Grassmannian/;

% data assumed to be reparameterized to consistent number of landmarks
n = size(X,1); p = size(X,2); N = size(X,3);   % p = embedding dim (2 or 3)

%% compute Karcher mean of affine-standardized shapes
X0 = X(:,:,1); % old default

% alternative default (circle!): WARNING! This can hinder convergence in some cases
% X0 = sqrt(2/n)*[cos(linspace(0,1,n+1)'*2*pi), sin(linspace(0,1,n+1)'*2*pi)];
% % remove duplicate point
% X0 = X0(1:end-1,:);

if ~isempty(varargin)
    tol = varargin{1};
else
    tol = 1e-8;
end

V = ones(n,p); Log_X = zeros(n,p,N); iter = 0;
Vhist = [];

disp('Computing Karcher mean...')
disp('-----||V||_f History-----')

while norm(V,'fro') >= tol && iter <= 100
    tic;
    if iter == 0
        Log_X(:,:,1) = zeros(n,p);
    end
    parfor i=1:N
        Log_X(:,:,i) = Gr_logmod(X0,X(:,:,i));
    end
    V = 1/N*sum(Log_X,3);
    X0 = Gr_exp(1,X0,V);
    nv = norm(V,'fro');
    Vhist(end+1) = nv; %#ok<AGROW>
    disp(['||V||_f = ',num2str(nv),' ... ',num2str(toc),' sec.']);
    iter = iter + 1;
end

if iter == 1000
    disp(['WARNING: Max iterations reached. Tangent norm = ',num2str(norm(V,'fro'))])
end
