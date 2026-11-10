function [] = plot_decision(r_vals, nre_vals, MMD, rslt, CASE, params, cmap)
%PLOT_DECISION  Visualize MMD decision landscapes with ambiguity overlays.
%
%   PLOT_DECISION(R_VALS, NRE_VALS, MMD, RSLT, CASE, PARAMS, CMAP) calls
%   decision_land to compute ambiguity and accept/reject probabilities,
%   then creates a stacked figure with 1-D decision curves (plot_study1),
%   a 2-D filled contour decision map (plot_study2), and an ambiguity
%   stem plot for each MMD response slice.
%
%   Inputs:
%     r_vals   - Vector of r-values (dimensionality parameter).
%     nre_vals - Vector of n-values (quadrature points).
%     MMD      - 3-D array of MMD statistics (r x n x responses).
%     rslt     - 3-D logical array of decision outcomes (1 = fail to reject).
%     CASE     - Optional case identifier vector; pass [] to omit.
%     params   - Structure of plotting parameters passed to plot_study1
%                and plot_study2.
%     cmap     - Colormap array for figures.
%
%   Example:
%     plot_decision(r_vals, nre_vals, MMD, rslt, [], params, jet(256));
%
%   See also:
%     decision_land, plot_study1, plot_study2
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% compute ambiguity
[ambig, pr0, pr1] = decision_land(r_vals, nre_vals, MMD, rslt);
for ii=1:size(MMD,3)
    % instantiate new figure for multiple responses
    if ii > 1
        figure;
    end

    % 1d decisions
    subplot(10,1,1:5), 
    plot_study1(r_vals, nre_vals, MMD(:,:,ii), rslt(:,:,ii), CASE, params); 
    colormap(cmap); set(gca, 'XScale','log','XTickLabel','','FontSize',24); 
    ax = gca; ax.Title.Visible = 'off'; ax.XLabel.Visible = 'off';
    if ii == 1
        ylabel('$$MMD(\mathcal{H},\rho_t,\hat{\rho}_t)$$','Interpreter','latex')
    else
        ylabel('$$MMD(\mathcal{G},\rho_t,\hat{\rho}_t)$$','Interpreter','latex')
    end
    
    % 2d decision
    if size(MMD,2) >= 2
        subplot(10,1,6:8), plot_study2(r_vals,nre_vals, MMD(:,:,ii), rslt(:,:,ii), CASE, params);
        % plot n(r) dimensionality constraint
        plot(linspace(2*min(nre_vals),max(r_vals),100),0.5*linspace(2*min(nre_vals), ...
             max(r_vals),100),'k','LineWidth',2)
        colormap(cmap); ylabel('$$n$$');
        set(gca, 'XScale','log','XTickLabel','','FontSize',24); 
        ax = gca; ax.Title.Visible = 'off'; ax.XLabel.Visible = 'off';
    end
    
    % Ambiguity
    subplot(10,1,9:10), 
    plot(r_vals, pr1(:,ii),'ko-','LineWidth',2,'MarkerSize',10); hold on;
    plot(r_vals, pr0(:,ii),'kx-','LineWidth',2,'MarkerSize',10);
    stem(r_vals, ambig(:,ii),'filled','LineWidth',2)
    set(gca,'XScale','log','FontSize',24,'XLim',[min(r_vals), max(r_vals)]); grid on; 
    ylabel('Ambiguity','Interpreter','latex'); xlabel('r (dimensionality)','Interpreter','latex')
end