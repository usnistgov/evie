function e03_srqd()
%E03_SRQD  G2Image step 3 -- the separable shape tensor decomposition.
%
%   SRQD factors every curve into parts that answer different questions:
%
%       Xre  =  Xstnd * P * R'  +  b
%
%     b      translation   -- where the shape is
%     R      rotation      -- how it is oriented
%     P      2x2 SPD       -- its size and anisotropic scaling
%     Xstnd  standardised  -- its undulation, with the other three divided out
%
%   The rotation is a SEPARATE factor, not folded into P: P is symmetric
%   positive-definite and carries only stretch. That is why sst_approx has to
%   run a Procrustes match when it rebuilds a physical shape -- Xstnd*P alone
%   is correct only up to a rotation.
%
%   Twin of examples/python/g2image/03_srqd.py.

    S = shared_setup('srqd');
    SST = S.SST;
    N = size(SST.Xstnd, 3);

    fprintf('\n%s\ng2image/e03  SRQD\n%s\n', repmat('=',1,72), repmat('=',1,72));
    fprintf('input : %d curves of varying length\n', numel(S.bnd));
    fprintf('n_re  : %d landmarks each\n\n', S.n_re);
    fprintf('  Xre    %-16s reparameterised, still physical\n', ...
            mat2str(size(SST.Xre)));
    fprintf('  Xstnd  %-16s standardised (the Grassmannian part)\n', ...
            mat2str(size(SST.Xstnd)));
    fprintf('  P      %-16s 2x2 SPD scaling per shape\n', mat2str(size(SST.P)));
    fprintf('  R      %-16s rotation per shape\n', mat2str(size(S.R)));
    fprintf('  b      %-16s translation per shape\n', mat2str(size(SST.b)));
    fprintf('  evals  %-16s eigenvalues of P per shape\n', ...
            mat2str(size(SST.evals)));

    % ---- the decomposition reconstructs the input, over the WHOLE ensemble --
    errs = zeros(1, N);
    no_rot = zeros(1, N);
    for i = 1:N
        recon = SST.Xstnd(:,:,i) * SST.P(:,:,i) * S.R(:,:,i)' + SST.b(i,:);
        errs(i) = max(max(abs(recon - SST.Xre(:,:,i))));
        plain = SST.Xstnd(:,:,i) * SST.P(:,:,i) + SST.b(i,:);
        no_rot(i) = max(max(abs(plain - SST.Xre(:,:,i))));
    end
    fprintf('\nXre = Xstnd*P*R'' + b   worst error over all %d shapes: %.2e\n', ...
            N, max(errs));
    fprintf('  The factorisation is exact -- it loses nothing, it only sorts.\n');
    fprintf('\ndrop the R'' and the error becomes image-scale:\n');
    fprintf('  median %.1f   worst %.1f pixels\n', median(no_rot), max(no_rot));
    fprintf('  shape 1 is the Procrustes reference, so R = I there and its\n');
    fprintf('  error stays %.1e -- which is why this is judged over the\n', ...
            no_rot(1));
    fprintf('  ensemble and not on one shape.\n');

    % ---- what P says --------------------------------------------------------
    ratio = SST.evals(:,1) ./ max(SST.evals(:,2), 1e-15);
    ratio(ratio < 1) = 1 ./ ratio(ratio < 1);
    fprintf('\nanisotropy (major/minor eigenvalue of P):\n');
    fprintf('  min %.2f   median %.2f   max %.2f\n', min(ratio), ...
            median(ratio), max(ratio));
    fprintf('  %d of %d shapes are more than 2:1 elongated\n', ...
            sum(ratio > 2), N);

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    idx = round(linspace(1, N, 5));
    for j = 1:5
        subplot(2, 5, j);
        plot(SST.Xre(:,1,idx(j)), SST.Xre(:,2,idx(j)), 'Color', [.5 .5 .5]);
        axis equal off; title(sprintf('%d physical', idx(j)));
        subplot(2, 5, 5 + j);
        plot(SST.Xstnd(:,1,idx(j)), SST.Xstnd(:,2,idx(j)), ...
             'Color', [0.43 0.64 0.38]);
        axis equal off; title('standardised');
    end
    print(f, fullfile(S.out_dir, 'matlab_g2image_03_srqd.png'), '-dpng');
    close(f);

    fprintf('\n--> Xstnd carries undulation, P carries scaling. Keeping them\n');
    fprintf('    apart is what lets a result say WHICH one differs.\n\n');
end
