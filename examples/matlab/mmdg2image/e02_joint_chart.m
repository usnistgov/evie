function e02_joint_chart()
%E02_JOINT_CHART  mmdG2Image step 2 -- put BOTH ensembles in ONE chart.
%
%   Before two populations can be compared they have to be described in the
%   same coordinates. sst_tPCA runs the whole single-dataset pipeline -- SRQD,
%   the Grassmannian mean, PGA, the SPD factor -- on the two ensembles
%   CONCATENATED, then hands back each half's coordinates separately.
%
%   That joint step is not a convenience, it is the requirement. Run the
%   pipeline twice, once per ensemble, and you get two different intrinsic
%   means, two different tangent spaces and two different bases. The resulting
%   coordinates would not be comparable, and any distance between them would be
%   meaningless while looking perfectly well-typed.
%
%   ⚠ PARITY: MATLAB returns SIX outputs (SST1, SST2, X0, U_r, P0, L_r);
%   the Python twin returns the same six from sst_tPCA but its shapemmd returns
%   NINE where this one returns ELEVEN -- P0 and L_r are dropped there.
%
%   Twin of examples/python/mmdg2image/02_joint_chart.py.

    S = shared_setup();
    [X1, X2, names] = temporal_ensembles(S);

    fprintf('\n%s\nmmdg2image/e02  One chart for both ensembles\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('  %s: %d curves\n  %s: %d curves\n\n', names{1}, numel(X1), ...
            names{2}, numel(X2));

    params = mmd_params();
    r = min(S.r, numel(X1) + numel(X2) - 1);
    [SST1, SST2, X0, U_r, P0, L_r] = sst_tPCA(r, S.n_re, X1, X2, params, S.stype);

    fprintf('\nsst_tPCA(r=%d, n_re=%d) on the CONCATENATION:\n\n', r, S.n_re);
    fprintf('  X0   %-14s ONE intrinsic mean for both ensembles\n', ...
            mat2str(size(X0)));
    fprintf('  U_r  %-14s ONE tangent basis\n', mat2str(size(U_r)));
    fprintf('  P0   %-14s ONE SPD mean\n', mat2str(size(P0)));
    fprintf('\n  %-8s gr_coords %-12s spd_coords %s\n', names{1}, ...
            mat2str(size(SST1.gr_coords)), mat2str(size(SST1.spd_coords)));
    fprintf('  %-8s gr_coords %-12s spd_coords %s\n', names{2}, ...
            mat2str(size(SST2.gr_coords)), mat2str(size(SST2.spd_coords)));
    fprintf(['\n  Both halves are expressed in the SAME basis. That is the only\n' ...
             '  reason a distance between them means anything.\n']);

    d1 = sqrt(sum(SST1.gr_coords.^2, 1)); s1 = sqrt(sum(SST1.spd_coords.^2, 1));
    d2 = sqrt(sum(SST2.gr_coords.^2, 1)); s2 = sqrt(sum(SST2.spd_coords.^2, 1));
    fprintf('\n  %-10s %13s %14s\n', '', 'dGr median', 'dSPD median');
    fprintf('  %-10s %13.4f %14.4f\n', names{1}, median(d1), median(s1));
    fprintf('  %-10s %13.4f %14.4f\n', names{2}, median(d2), median(s2));
    fprintf(['\n  A gap here is suggestive, not a result -- eyeballing medians\n' ...
             '  is not a hypothesis test. e03 does the test.\n']);

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    subplot(1,2,1); hold on;
    plot(d1, s1, 'o', 'MarkerSize', 4, 'Color', [0.22 0.53 0.90]);
    plot(d2, s2, 'o', 'MarkerSize', 4, 'Color', [0.90 0.40 0.40]);
    xlabel('||gr\_coords||  undulation radius'); ylabel('||spd\_coords||  scaling radius');
    title('Both ensembles in the shared chart'); legend(names, 'Location','best');
    grid on;

    subplot(1,2,2); hold on;
    plot(SST1.gr_coords(1,:), SST1.gr_coords(2,:), 'o', 'MarkerSize', 4, ...
         'Color', [0.22 0.53 0.90]);
    plot(SST2.gr_coords(1,:), SST2.gr_coords(2,:), 'o', 'MarkerSize', 4, ...
         'Color', [0.90 0.40 0.40]);
    xlabel('PGA mode 1'); ylabel('PGA mode 2');
    title('First two Grassmannian normal coordinates'); grid on;
    print(f, fullfile(S.out_dir, 'matlab_mmd_02_joint_chart.png'), '-dpng');
    close(f);

    fprintf('\n--> One mean, one basis, both ensembles. Comparability is\n');
    fprintf('    constructed, not assumed.\n\n');
end
