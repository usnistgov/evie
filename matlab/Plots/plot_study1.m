function [MMDavg] = plot_study1(params1, params2, MMD, rslt, CASE, mmd_params, varargin)
%PLOT_STUDY1  Plot MMD values with decision scatter points along dimensionality.
%
%   MMDAVG = PLOT_STUDY1(PARAMS1, PARAMS2, MMD, RSLT, CASE, MMD_PARAMS)
%   generates a 1-D plot of MMD values against the first parameter vector,
%   overlays accept/reject decision scatter points colored by the second
%   parameter, and computes the conditional average of MMD over non-NaN
%   entries.
%
%   Name-value options:
%     'FontSize'   - Axis label font size (default 16).
%     'LineWidth'  - Line width for data and average (default 2).
%     'MarkerSize' - Scatter marker size (default 100).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     plot_study2, plot_decision, decision_land
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('FontSize', 16, 'LineWidth', 2, 'MarkerSize', 100, 'IsOctave', []);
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

%% ---- Plot ---------------------------------------------------------------
[P1, P2] = meshgrid(params1,params2); P1 = P1'; P2 = P2';
% shape dimensionality response
h = plot(P1(1,:)', MMD,'Color',0.75*ones(1,3)); hold on;

% emphasize decision
rslt = (rslt == 1);

% compute conditional average over n and plot
inotnan = ~isnan(MMD); MMDavg = NaN*ones(size(MMD,1),1);
for i=1:size(MMD,2)
    MMDavg(inotnan(:,i)) = mean(MMD(inotnan(:,i),i:end),2);
    inotnan(inotnan(:,i),:) = false;
end
grid on; colorbar;
% plot failure to reject data
scatter(P1(rslt),reshape(MMD(rslt),sum(rslt,'all'),1), ...
                opts.MarkerSize,P2(rslt),'LineWidth',opts.LineWidth);
% plot reject data
scatter(P1(~rslt),reshape(MMD(~rslt),sum(~rslt,'all'),1), ...
                opts.MarkerSize,reshape(P2(~rslt),sum(~rslt,'all'),1),'x','LineWidth',opts.LineWidth);
% plot conditional average over nodes
plot(params1,MMDavg,'k','LineWidth',opts.LineWidth)

% format
if ~isempty(CASE)
    title_str = ['CASE: (',num2str(CASE(1)),', ',num2str(CASE(2)),'),', ...
           '  Version: ',mmd_params.version];
else
    title_str = ['Version: ',mmd_params.version];
end
set(gca,'XLim',[min(params1) max(params1)],'FontSize',opts.FontSize)
if opts.IsOctave
    title(title_str);
    xlabel('r (dimensionality)');
    ylabel('MMD(H, rho_t, rho_hat_t)');
else
    title(title_str,'Interpreter','latex','FontSize',opts.FontSize+2);
    xlabel('r (dimensionality)','Interpreter','latex','FontSize',opts.FontSize);
    ylabel('$$MMD(\mathcal{F},\rho_t,\hat{\rho}_t)$$','Interpreter','latex','FontSize',opts.FontSize);
end
