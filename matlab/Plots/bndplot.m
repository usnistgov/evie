function [h] = bndplot(fig, x, y, f)
%BNDPLOT  Plot a boundary curve colored by a scalar field.
%
%   H = BNDPLOT(FIG, X, Y, F) plots the boundary defined by the coordinate
%   vectors X and Y on figure FIG using a surf-based approach with
%   interpolated edge colors. The scalar field F is mapped to the current
%   colormap along the curve.
%
%   Inputs:
%     fig  - Figure handle where the plot will be drawn.
%     x    - Vector of x-coordinates defining the boundary.
%     y    - Vector of y-coordinates defining the boundary.
%     f    - Vector of scalar values used for color mapping along the
%            boundary.
%
%   Outputs:
%     h    - Handle to the surface object created by surf.
%
%   Example:
%     fig = figure;
%     h   = bndplot(fig, theta, phi, values);
%
%   See also:
%     plot_PGA_modes, plot_sst
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
figure(fig); hold on;
% cmap = colormap;
% con_min = min(f);
% con_max = max(f);
% ind_c = round((size(cmap,1)-1)*f/(con_max-con_min))+1;
% 
% c = round(1+(size(cmap,1)-1)*(f - min(f))/(max(f)-min(f)));
% 
% set(gca,'ColorOrder',cmap(ind_c));

% plot line segments on existing fig
% for k = 1:(length(x)-1)
%     line(x(k:k+1),y(k:k+1),f(k:k+1),'color',cmap(c(k),:),'linewidth',5)
% end
% view(2); 
% axis tight; colorbar; caxis([con_min con_max]);

%%
% n = length(f);
% p = plot(x,y,'r', 'LineWidth',5);
% 
% % modified jet-colormap
% cd = [uint8(jet(n)*255) uint8(f)].';
% 
% drawnow
% set(p.Edge, 'ColorBinding','interpolated', 'ColorData',cd)

%% Prepare matrix data
xx=[x x]; yy=[y y]; zz=zeros(size(xx)); cc =[f f];

% draw the surface
h=surf(xx,yy,zz,cc,'EdgeColor','interp','FaceColor','none','linewidth',4) ;
view(2); colorbar; axis tight;