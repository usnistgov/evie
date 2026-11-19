function [] = mmd_plot_suite(SST1, SST2, X0, U_r, cmap, lbl, varargin)
%MMD_PLOT_SUITE  Generate a comparison visualization suite for two shape datasets.
%
%   MMD_PLOT_SUITE(SST1, SST2, X0, U_R, CMAP, LBL) approximates shapes at
%   the current dimensionality, normalizes distances, and creates scatter,
%   histogram, and surface plots for geodesic and product manifold metrics.
%   Also produces 2-D marginal scatter matrices for the normal coordinates.
%
%   Name-value options:
%     'FontSize'   - Axis label font size (default 16).
%     'LineWidth'  - Line width for scatter markers (default 2).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     plot_sst, sst_approx, plot_decision
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('FontSize', 16, 'LineWidth', 2, 'IsOctave', []);
k = 1;
while k <= numel(varargin)
    if ischar(varargin{k}) && isfield(opts, varargin{k})
        opts.(varargin{k}) = varargin{k+1};
        k = k + 2;
    else
        k = k + 1;
    end
end
if isempty(opts.IsOctave)
    opts.IsOctave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
end
is_octave = opts.IsOctave;

N1 = size(SST1.Xre,3); N2 = size(SST2.Xre,3);

%% Approximate shapes with max r-dim. 
r = size(U_r,2);
disp(['Computing 1st SST r = ',num2str(r),' dim. approximations...']);
tic; SST1 = sst_approx(SST1, X0, U_r); approx_run_time = toc;
disp(['Finished in ', num2str(approx_run_time),' sec.'])

disp(['Computing 2nd SST r = ',num2str(r),' dim. approximations...']);
tic; SST2 = sst_approx(SST2, X0, U_r); approx_run_time = toc;
disp(['Finished in ', num2str(approx_run_time),' sec.'])

% normalize distances for visualizations
dGr_nml1 = SST1.dGr/max([SST1.dGr; SST2.dGr]);
dGr_nml2 = SST2.dGr/max([SST1.dGr; SST2.dGr]);
% normalize distances for visualizations
dSPD_nml1 = SST1.dSPD/max([SST1.dSPD; SST2.dSPD]);
dSPD_nml2 = SST2.dSPD/max([SST1.dSPD; SST2.dSPD]);

% scatter distances
figure();
h_sc = scatter(dGr_nml1,dSPD_nml1,50,SST1.dProd,'filled','MarkerEdgeColor','k');
if is_octave
    try set(h_sc, 'MarkerFaceAlpha', 0.5); end
else
    alpha(0.5);
end
hold on;
scatter(dGr_nml2,dSPD_nml2,75,SST2.dProd,'LineWidth',opts.LineWidth);
colorbar; grid on; axis equal; colormap(cmap); set(gca,'FontSize',opts.FontSize)
if is_octave
    xlabel('d_{Gr}([X_0], {[X]})')
    ylabel('d_{SPD}(P_0, {P})')
else
    xlabel('$$ d_{\mathcal{G}_r}([X_0],\lbrace [X] \rbrace) $$','Interpreter','latex','FontSize',opts.FontSize)
    ylabel('$$ d_{S^2_{++}}(P_0,\lbrace P \rbrace )$$','Interpreter','latex','FontSize',opts.FontSize)
end
legend(lbl{1}, lbl{2})

% product metric
pct = 0.1;
figure;
if is_octave
    % Octave: use hist with transparency via FaceAlpha
    [n1, x1] = hist(SST1.dProd, ceil(pct*N1));
    h1 = bar(x1, n1, 'FaceColor', 'b', 'EdgeColor', 'k');
    try set(h1, 'FaceAlpha', 0.5); end
    hold on;
    [n2, x2] = hist(SST2.dProd, ceil(pct*N2));
    h2 = bar(x2, n2, 'FaceColor', 'r', 'EdgeColor', 'k');
    try set(h2, 'FaceAlpha', 0.5); end
    xlabel('d_{Gr x P}(([X_0],P_0), .)')
    legend(lbl{1}, lbl{2})
else
    histfit(SST1.dProd,ceil(pct*N1),'gamma'); alpha(0.5);
    hold on; histfit(SST2.dProd,ceil(pct*N2),'gamma'); alpha(0.5);
    xlabel('$$d_{\mathcal{G}_r\times \mathcal{P}}(([\widetilde{X}_0],P_0), \cdot)$$','Interpreter','latex','FontSize',opts.FontSize)
    legend(lbl{1},['Gamma fit, ', lbl{1}], lbl{2},['Gamma fit, ', lbl{2}])
end
set(gca,'FontSize',opts.FontSize);

% normalized undulation distances
figure;
if is_octave
    [n1, x1] = hist(dGr_nml1, ceil(pct*N1));
    h1 = bar(x1, n1, 'FaceColor', 'b', 'EdgeColor', 'k');
    try set(h1, 'FaceAlpha', 0.5); end
    hold on;
    [n2, x2] = hist(dGr_nml2, ceil(pct*N2));
    h2 = bar(x2, n2, 'FaceColor', 'r', 'EdgeColor', 'k');
    try set(h2, 'FaceAlpha', 0.5); end
    xlabel('d_{Gr}([X_0], {[X]})')
    legend(lbl{1}, lbl{2})
else
    histfit(dGr_nml1,ceil(pct*N1),'gamma'); alpha(0.5);
    hold on; histfit(dGr_nml2,ceil(pct*N2),'gamma'); alpha(0.5);
    xlabel('$$d_{\mathcal{G}_r}([\widetilde{X}_0], \lbrace [\widetilde{X}]\rbrace )$$','Interpreter','latex','FontSize',opts.FontSize)
    legend(lbl{1},['Gamma fit, ', lbl{1}], lbl{2},['Gamma fit, ', lbl{2}])
end
set(gca,'FontSize',opts.FontSize);

% normalized scale distances
figure;
if is_octave
    [n1, x1] = hist(dSPD_nml1, ceil(pct*N1));
    h1 = bar(x1, n1, 'FaceColor', 'b', 'EdgeColor', 'k');
    try set(h1, 'FaceAlpha', 0.5); end
    hold on;
    [n2, x2] = hist(dSPD_nml2, ceil(pct*N2));
    h2 = bar(x2, n2, 'FaceColor', 'r', 'EdgeColor', 'k');
    try set(h2, 'FaceAlpha', 0.5); end
    xlabel('d_{P}(P_0, {P})')
    legend(lbl{1}, lbl{2})
else
    histfit(dSPD_nml1,ceil(pct*N1),'gamma'); alpha(0.5);
    hold on; histfit(dSPD_nml2,ceil(pct*N2),'gamma'); alpha(0.5);
    xlabel('$$d_{\mathcal{P}}(P_0, \lbrace P \rbrace)$$','Interpreter','latex','FontSize',opts.FontSize)
    legend(lbl{1},['Gamma fit, ', lbl{1}], lbl{2},['Gamma fit, ', lbl{2}])
end
set(gca,'FontSize',opts.FontSize);

% Plot SSTs (these can be expensive!)
figure; plot_sst(SST1, 'prod'); colormap(cmap); set(gca,'YDir','reverse');
clim_val = [0, max([SST1.dProd; SST2.dProd])];
if is_octave
    caxis(clim_val);
    title('d_{Gr x P}(([X_0],P_0), .)')
else
    clim(clim_val);
    title('$$d_{\mathcal{G}_r\times \mathcal{P}}(([\widetilde{X}_0],P_0), \cdot)$$','Interpreter','latex');
end
figure; plot_sst(SST2, 'prod'); colormap(cmap); set(gca,'YDir','reverse');
if is_octave
    caxis(clim_val);
    title('d_{Gr x P}(([X_0],P_0), .)')
else
    clim(clim_val);
    title('$$d_{\mathcal{G}_r\times \mathcal{P}}(([\widetilde{X}_0],P_0), \cdot)$$','Interpreter','latex');
end

% Plot 2D marginals (MATLAB only - gplotmatrix not available in Octave)
if ~is_octave
    T = [SST1.gr_coords SST2.gr_coords];
    S = [SST1.spd_coords SST2.spd_coords];
    group1 = cat(1,repcell(lbl{1},N1,1),repcell(lbl{2},N2,1));
    figure; gplotmatrix(T(1:min(10,size(T,1)),:)',[],group1);
    figure; gplotmatrix(S(1:3,:)',[],group1);
end

end