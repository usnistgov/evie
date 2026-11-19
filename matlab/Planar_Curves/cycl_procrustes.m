function [Xmtch, Xp_star, p_star, O_star, obj] = cycl_procrustes(X, Y, varargin)
%CYCL_PROCRUSTES  Align two matrices by a cyclic row shift and orthogonal rotation.
%
%   [XMTCH, XP_STAR, P_STAR, O_STAR, OBJ] = CYCL_PROCRUSTES(X, Y)
%   finds the cyclic row shift and orthogonal rotation that maximize the
%   Schatten-1 (nuclear) norm of X'*Y.  By default, circular
%   cross-correlations are computed via FFT (O(m^2 n log n)), which is
%   efficient when the column count m is small and the row count n is large.
%
%   [XMTCH, ...] = CYCL_PROCRUSTES(X, Y, 'fast', false) uses a brute-force
%   loop over all n shifts with parfor (O(n) SVDs).  This is slower for
%   typical planar curves (m=2, large n) but may be useful for didactic
%   purposes or when m is comparable to n.
%
%   Inputs:
%     X     - n-by-m matrix whose rows may be cyclically shifted.
%     Y     - n-by-m reference matrix (same size as X).
%
%   Name-value options:
%     'fast' - Logical (default true).  When true, uses FFT-based circular
%              cross-correlations.  When false, uses an exhaustive parfor
%              loop over all shifts.
%
%   Outputs:
%     Xmtch   - X after the optimal shift and the optimal orthogonal
%               rotation.
%     Xp_star - X after the optimal shift, before rotation.
%     p_star  - 1-based index of the optimal cyclic shift.
%     O_star  - Orthogonal m-by-m matrix that aligns Xp_star with Y.
%     obj     - n-by-1 vector containing the nuclear-norm objective for
%               every possible shift; obj(p_star) is the maximal value.
%
%   Notes:
%     - Both methods produce identical results (within floating-point
%       tolerance).  The FFT method is O(m^2 n log n) and is preferred
%       when m is small (2-3) and n is large (10^3 - 10^6).
%     - The brute-force method uses parfor for parallelism.
%     - The nuclear-norm (Schatten-1) objective is: sum(svd(X_p' * Y)),
%       where X_p is X cyclically shifted by p rows.
%     - References: Gower & Dijksterhuis (2004), Procrustes Problems;
%       Bhatia (1997), Matrix Analysis.
%
%   Example:
%     rng(1);
%     X = randn(200, 2);
%     Y = [X(50:end,:); X(1:49,:)];
%     [Xmtch, ~, p_star] = cycl_procrustes(X, Y);
%     fprintf('Optimal shift: %d\n', p_star);
%
%   See also:
%     procrustes_match
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Input validation -------------------------------------------------
if nargin < 2
    error('CYCL_PROCRUSTES:badInput', 'Two input matrices (X,Y) are required.');
end
[nX, mX] = size(X);
[nY, mY] = size(Y);
if nX ~= nY, error('CYCL_PROCRUSTES:badInput', 'X and Y must have the same number of rows.'); end
if mX ~= mY, error('CYCL_PROCRUSTES:badInput', 'X and Y must have the same number of columns.'); end
n = nX;
m = mX;

%% ---- Parse name-value options -----------------------------------------
use_fft = true;   % default: fast (FFT) method
k = 1;
while k <= numel(varargin)
    if ischar(varargin{k}) && strcmpi(varargin{k}, 'fast')
        use_fft = logical(varargin{k+1});
        k = k + 2;
    else
        error('CYCL_PROCRUSTES:badOption', 'Unknown option: %s', varargin{k});
        k = k + 1; %#ok<UNRCH>
    end
end

%% ---- Compute objective for all shifts ---------------------------------
if use_fft
    % FFT-based circular cross-correlations: O(m^2 n log n)
    Xf = fft(X, n, 1);
    Yf = fft(Y, n, 1);

    % C(p,j,k) = sum_i X((i+p) mod n, j) * Y(i, k) for each shift p
    C = zeros(n, m, m);
    for j = 1:m
        prod_jk = Xf(:,j) .* conj(Yf);      % n-by-m (complex)
        corr_jk = real(ifft(prod_jk, [], 1)); % n-by-m
        C(:,j,:) = corr_jk;
    end

    % Nuclear norm for each shift
    obj = zeros(n, 1);
    for p = 1:n
        Cp = squeeze(C(p,:,:));  % m-by-m
        obj(p) = sum(svd(Cp));
    end
else
    % Brute-force exhaustive search: O(n) SVDs with parfor
    fobj = @(A, B) sum(svd(A' * B));
    obj = zeros(n, 1);
    parfor p = 1:n-1
        Xp = [X(p+1:end,:); X(1:p,:)];
        obj(p) = fobj(Xp, Y);
    end
    obj(n) = fobj(X, Y);
end

%% ---- Optimal shift ----------------------------------------------------
[~, p_raw] = max(obj);

%% ---- Build shifted matrix ---------------------------------------------
% The two methods use different indexing conventions for the shift:
%   FFT:   p=1 means zero shift, so shift by (p_raw - 1) rows
%   Brute: p=n means zero shift (loop runs 1..n-1), so shift by p_raw rows
if use_fft
    Xp_star = [X(p_raw:end,:); X(1:p_raw-1,:)];
    p_star  = p_raw;   % 1-based: p_star=1 means no shift
else
    Xp_star = [X(p_raw+1:end,:); X(1:p_raw,:)];
    p_star  = p_raw;   % 1-based: p_star=n means no shift
end

%% ---- Orthogonal Procrustes for the chosen shift -----------------------
[U, ~, V] = svd(Xp_star' * Y);
O_star = U * V';

%% ---- Apply rotation ---------------------------------------------------
Xmtch = Xp_star * O_star;

end
