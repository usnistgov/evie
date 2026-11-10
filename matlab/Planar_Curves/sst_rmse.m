function R = sst_rmse(SST, X0, U_r, T)
%SST_RMSE  Reconstruction errors and worst-case analysis for SST shapes.
%
%   R = SST_RMSE(SST, X0, U_R, T) reconstructs each shape from its
%   r-dimensional PGA basis, measures RMSE against the original physical
%   shape, identifies the worst-case reconstruction, and computes
%   multi-resolution reconstructions at r/4, r/2, and r.  When chebfun is
%   available (MATLAB only), Lipschitz constants of the Chebyshev
%   interpolant derivative are estimated at each resolution.
%
%   Inputs:
%     SST  - SST struct with fields: .Xre, .Xstnd, .P, .b (see SRQD).
%     X0   - Grassmannian intrinsic mean (n_re x 2).
%     U_r  - PGA principal directions (2*n_re x r).
%     T    - Grassmannian normal coordinates (r x N).
%
%   Output:
%     R - Struct with fields:
%           .err       - Per-shape RMSE (N x 1).
%           .err_dim   - RMSE at each basis dimension (r x N).
%           .i_chk     - Index of worst-case shape.
%           .Xphys     - Original physical shape of worst case (n_re x 2).
%           .Xhat      - Reconstructed worst-case shape (n_re x 2).
%           .Diff      - Pointwise displacement Xhat - Xphys (n_re x 2).
%           .err_chk   - Maximum pointwise error of worst case (scalar).
%           .i_err     - Landmark index of maximum pointwise error.
%           .dims      - Multi-resolution dimensions [r/4; r/2; r].
%           .Xhat_dims - Cell array of closed reconstructions at each dim.
%           .Lipschitz - Lipschitz constants at each dim (zeros if no chebfun).
%           .has_cheb  - Logical, true when Lipschitz was computed.
%
%   See also: sst_approx, Gr_exp, procrustes_match, planar_reparam
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;

n_re = size(SST.Xstnd, 1);
N    = size(SST.Xstnd, 3);
r    = size(T, 1);

Xpol   = SST.Xstnd;
pi_inv = SST.P;

%% Per-shape RMSE and dimensional convergence
err     = zeros(N, 1);
err_dim = zeros(size(U_r, 2), N);

disp('Computing reconstruction errors...');
for i = 1:N
    Xphys_i = SST.Xre(:,:,i) - ones(n_re, 2) * diag(SST.b(i,:));
    Xgr     = procrustes_match(Gr_exp(1, X0, reshape(U_r * T(:,i), n_re, 2)), Xpol(:,:,i));
    Xhat_i  = procrustes_match(Xgr * pi_inv(:,:,i), Xphys_i);
    err(i)  = sqrt((1/n_re) * sum(vecnorm(Xhat_i - Xphys_i, 2, 2)));

    % per-dimension convergence
    for ir = 1:size(U_r, 2)
        Xgr    = procrustes_match(Gr_exp(1, X0, reshape(U_r(:,1:ir) * T(1:ir,i), n_re, 2)), Xpol(:,:,i));
        Xhat_i = procrustes_match(Xgr * pi_inv(:,:,i), Xphys_i);
        err_dim(ir, i) = sqrt((1/n_re) * sum(vecnorm(Xhat_i - Xphys_i, 2, 2)));
    end
end

%% Worst-case reconstruction detail
[~, i_chk] = max(err);
Xphys = SST.Xre(:,:,i_chk) - ones(n_re, 2) * diag(SST.b(i_chk,:));
Xgr   = procrustes_match(Gr_exp(1, X0, reshape(U_r * T(:,i_chk), n_re, 2)), Xpol(:,:,i_chk));
Xhat  = procrustes_match(Xgr * pi_inv(:,:,i_chk), Xphys);
Diff  = Xhat - Xphys;
[err_chk, i_err] = max(sqrt(sum(Diff.^2, 2)));

%% Multi-resolution reconstructions at r/4, r/2, r
dims      = [floor(r/4); floor(r/2); r];
Xhat_dims = cell(3, 1);
Lipschitz = zeros(3, 1);
has_cheb  = ~is_octave && exist('chebfun', 'file') ~= 0;

for k = 1:3
    Xmtch = procrustes_match( ...
        Gr_exp(1, X0, reshape(U_r(:,1:dims(k)) * T(1:dims(k),i_chk), n_re, 2)), ...
        Xpol(:,:,i_chk));
    Xhat_dims{k} = procrustes_match(Xmtch * pi_inv(:,:,i_chk), Xphys);
    Xhat_dims{k} = [Xhat_dims{k}; Xhat_dims{k}(1,:)]; % close the curve

    % Lipschitz constant via Chebyshev interpolant derivative
    if has_cheb
        [~,~,~,~,~,c_fun] = planar_reparam(Xhat_dims{k}, n_re, 'cheb');
        dc = abs(diff(c_fun));
        Lipschitz(k) = max(vecnorm(dc(linspace(-1,1,n_re)'), 2, 2));
    end
end

%% Pack output struct
R.err       = err;
R.err_dim   = err_dim;
R.i_chk     = i_chk;
R.Xphys     = Xphys;
R.Xhat      = Xhat;
R.Diff      = Diff;
R.err_chk   = err_chk;
R.i_err     = i_err;
R.dims      = dims;
R.Xhat_dims = Xhat_dims;
R.Lipschitz = Lipschitz;
R.has_cheb  = has_cheb;

end
