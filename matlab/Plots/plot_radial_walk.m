function fig = plot_radial_walk(X0, P0, X, U_r, varargin)
%PLOT_RADIAL_WALK  Animate radial geodesic walks from the mean to sample shapes.
%
%   FIG = PLOT_RADIAL_WALK(X0, P0, X, U_R) generates an animated GIF
%   visualizing radial walks from the reference shape to each sample shape.
%
%   Name-value options:
%     'LineWidth'  - Line width for shape outlines (default 2).
%     'MarkerSize' - Scatter marker size (default 50).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     plot_nml_coords, Gr_exp, Gr_logmod
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('LineWidth', 2, 'MarkerSize', 50, 'IsOctave', []);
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

Nsmpl = size(X,3); n_re = size(X0,1);
% repeat last shape for visual continuity

dGr = zeros(Nsmpl+1,1);
for i = 1:Nsmpl
    % matched Grassmannian distance
    dGr(i) = dGr_np(X0,X(:,:,i));
end

%% Build geodesics
Xmu  = X0*P0; 
shft0 = max(Xmu(:,1)) - min(Xmu(:,1));
Xscl = pagemtimes(X,P0);
shft1 = max(Xscl(:,1,:),[],'all') - min(Xscl(:,1,:),[],'all');

% Figure and options
fig = gcf; axis equal;
gifname = 'Radial_Sweep.gif';

t = linspace(0,1,100); t = [t, t(end-1:-1:2)];
for ii=1:length(t)
    
    for i=1:Nsmpl
        subplot(Nsmpl,2,2*i); 
        hold on; axis equal; set(gca,'Visible', 'off');

        % plot nominal shapes
        
        h0(i)  = scatter(Xmu(:,1) - shft0/1.5, Xmu(:,2), opts.MarkerSize, 1:n_re);
        X1  = Xscl(:,:,i);
        h1(i)  = scatter(X1(:,1) + shft1/1.5, X1(:,2), opts.MarkerSize, 1:n_re);

        %  Centroid shift
        C = -(shft0/1.5)*(1-t) + t*(shft1/1.5);
        % compute direction
        [H] = Gr_logmod(X0,X(:,:,i));

        % shape geodesic
        Gr_geo = procrustes_match(Gr_exp(t(ii),X0,H), X(:,:,i));
        Xgeo = Gr_geo*P0;

        % plot geodesic shape
        hGeo(i)  = scatter(Xgeo(:,1) + C(ii), Xgeo(:,2), 25, 1:n_re, 'filled');
        if ~opts.IsOctave
            alpha(0.75);
        end
        hGeof(i) = fill(Xgeo(:,1) + C(ii), Xgeo(:,2),'k','FaceAlpha',0.25,'EdgeColor','k');

        % linear interpolation
        XLin = X0*P0*(1-t(ii)) + X1*t(ii); XLin = [XLin; XLin(1,:)];
        hLin(i) = plot(XLin(:,1) + C(ii), XLin(:,2), 'r--');

        % plot radial line segements
        T = t(ii)*U_r(:,1:2)'*reshape(H,2*n_re,1);
        subplot(Nsmpl,2,1:2:2*Nsmpl), hDir(i) = quiver(0,0,T(1),T(2),1,'k','LineWidth',opts.LineWidth,'Marker','.');

    end
    % build gif
    figure(fig); frame = getframe(fig); 
    [A,map] = rgb2ind(frame2im(frame),256);
    if ii == 1
        imwrite(A,map,gifname,'gif','LoopCount',Inf,'DelayTime',0.05);
    else
        imwrite(A,map,gifname,'gif','WriteMode','append','DelayTime',0.05);
    end
    delete([h0,h1,hGeo,hGeof,hLin, hDir]);
    
end