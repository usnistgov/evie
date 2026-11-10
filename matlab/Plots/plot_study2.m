function [h] = plot_study2(params1, params2, MMD, rslt, CASE, mmd_params, varargin)
%PLOT_STUDY2  Create a filled contour plot of MMD values with decision overlays.
%
%   H = PLOT_STUDY2(PARAMS1, PARAMS2, MMD, RSLT, CASE, MMD_PARAMS)
%   creates a filled contour plot of the MMD statistic over the
%   (params1, params2) grid and overlays accept/reject decision scatter
%   points. Adds titles and axis labels based on the CASE information.
%
%   Name-value options:
%     'FontSize'   - Axis label font size (default 16).
%     'LineWidth'  - Line width for scatter markers (default 2).
%     'MarkerSize' - Scatter marker size (default 100).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     plot_study1, plot_decision, decision_land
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
% emphasize decision
rslt = (rslt == 1);

[P1, P2] = meshgrid(params1,params2); P1 = P1'; P2 = P2';
if opts.IsOctave
    h = contourf(P1,P2,MMD,50); colorbar;
else
    h = contourf(P1,P2,MMD,50,'EdgeColor','none','FaceAlpha',0.5); colorbar;
end
hold on; set(gca,'XScale','log'); grid on;
contour(P1,P2,MMD);

if ~isempty(CASE)
    title_str = ['CASE: (',num2str(CASE(1)),', ',num2str(CASE(2)),'),', ...
           '  Version: ',mmd_params.version];
else
    title_str = ['Version: ',mmd_params.version];
end
set(gca,'FontSize',opts.FontSize)
if opts.IsOctave
    xlabel('r (dimensionality)');
    ylabel('n (quadrature points)');
    title(title_str);
else
    title(title_str,'Interpreter','latex','FontSize',opts.FontSize+2);
    xlabel('r (dimensionality)','Interpreter','latex','FontSize',opts.FontSize);
    ylabel('n (quadrature points)','Interpreter','latex','FontSize',opts.FontSize);
end

scatter(reshape(P1(rslt),sum(rslt(:)),1), ...
        reshape(P2(rslt),sum(rslt(:)),1),opts.MarkerSize*0.75,MMD(rslt),'LineWidth',opts.LineWidth);
scatter(P1(~rslt),P2(~rslt),opts.MarkerSize,MMD(~rslt),'x','LineWidth',opts.LineWidth);