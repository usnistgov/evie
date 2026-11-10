function [dGr,dPre] = piecewise_walk_v2(X, P0)
%PIECEWISE_WALK_V2  Visualise a piecewise geodesic walk between a sequence of shapes.
%
%   [DGR, DPRE] = PIECEWISE_WALK_V2(X, P0) takes a 3-D array X of size
%   n_re-by-d-by-N (landmarks x dimensions x number of samples) and a
%   reference matrix P0 (typically a rotation or scaling matrix).  It
%   computes the Grassmannian distance before and after alignment for each
%   step and generates a GIF visualising the deformation.
%
%   Inputs:
%     X     - 3-D array of shapes (n_re-by-d-by-N).
%     P0    - d-by-d reference matrix (e.g., identity or a rotation).
%
%   Outputs:
%     dGr   - (N+1)-by-1 vector of Grassmannian distances after alignment.
%     dPre  - (N+1)-by-1 vector of pre-alignment Grassmannian distances.
%
%   Notes:
%     - Requires the external colormap package crameri.
%     - Generates a GIF file named PW_Interp_v2.gif in the current folder.
%     - The first shape is appended to the end of the sequence for visual
%       loop continuity.
%
%   Example:
%     X = rand(100, 2, 5);
%     [dGr, dPre] = piecewise_walk_v2(X, eye(2));
%
%   See also:
%     cycl_procrustes, affine_trans, procrustes_match, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

Nsmpl = size(X,3); d = size(X,2); n_re = size(X,1);
ind = linspace(1,n_re,n_re)';
% repeat last shape for visual continuity
X = cat(3,X,X(:,:,1)); Nsmpl = Nsmpl + 1;

dGr = zeros(Nsmpl+1,1); dPre = dGr;
R = zeros(d,d,Nsmpl); R(:,:,1) = eye(d);

for i = 2:Nsmpl
    % pre-match Grassmannian distance
    dPre(i) = dGr_np(X(:,:,i-1),X(:,:,i));
    % Cyclic Procrustes Align
    Xmtch = cycl_procrustes(X(:,:,i)*P0, X(:,:,i-1)*P0);
    % Standardize
    [~,Xpol] = affine_trans(Xmtch);
    % Procrustes Align
    [X(:,:,i), R(:,:,i)] = procrustes_match(Xpol, X(:,:,i-1));
    % matched Grassmannian distance
    dGr(i) = dGr_np(X(:,:,i-1),X(:,:,i));
end

%% build geodesics
L = linspace(0,sum(dGr),50*Nsmpl);
cumd = cumsum(dGr);
Nc = histcounts(L,cumd);

% Figure and options
cmap = crameri('vikO'); fig = gcf;
colormap(fig,cmap); gifname = 'PW_Interp_v2.gif';
sgn = -1; % walk back and forth

% plot distances along path
subplot(2,1,1), plot([0 sum(dGr)], [0 0],'k-','LineWidth',2);
hold on; axis equal tight;fig.CurrentAxes.Visible = 'off';
scatter(cumd', zeros(1,Nsmpl+1),'ko','LineWidth',2)

% build deformations
subplot(2,1,2), hold on; axis equal; fig.CurrentAxes.Visible = 'off';
for i=1:Nsmpl-1
    t = linspace(0,1,Nc(i));

    % plot nominal shapes
    X0  = X(:,:,i)*R(:,:,i)'*P0*R(:,:,i); LX0 = max(X0(:,1)) - min(X0(:,1));
    h0  = scatter(X0(:,1) - sgn*LX0/1.5, X0(:,2), 50, ind);

    X1  = X(:,:,i+1)*R(:,:,i+1)'*P0*R(:,:,i+1); LX1 = max(X1(:,1)) - min(X1(:,1));
    h1  = scatter(X1(:,1) + sgn*LX1/1.5, X1(:,2), 50, ind);

    % centroid shift
    C = -sgn*(LX0/1.5)*(1-t) + sgn*t*(LX1/1.5);
    % compute direction
    [Del] = Gr_logmod(X(:,:,i),X(:,:,i+1));

    % build geodesic *.gif
    for ii=1:length(t)
        % shape geodesic
        Gr_geo = Gr_exp(t(ii),X(:,:,i),Del);
        Xgeo = Gr_geo*R(:,:,i+1)'*P0*R(:,:,i+1);

        % Grassmannian interpolation
        hGeo  = scatter(Xgeo(:,1)+C(ii), Xgeo(:,2), 25, ind, 'filled'); alpha(0.75);
        hGeof = fill(Xgeo(:,1)+C(ii), Xgeo(:,2),'k','FaceAlpha',0.25,'EdgeColor','k');

        % linear interpolation
        XLin = X0*(1-t(ii)) + X1*t(ii); XLin = [XLin; XLin(1,:)];
        hLin = plot(XLin(:,1)+C(ii), XLin(:,2), 'r--');

        % plot distance
        subplot(2,1,1), hd = scatter(cumd(i)*(1-t(ii)) + cumd(i+1)*t(ii),0,75, ...
                                     'k','filled');

        % build gif
        figure(fig); frame = getframe(fig);
        [A,map] = rgb2ind(frame2im(frame),256);
        if ii == 1 && i == 1
            imwrite(A,map,gifname,'gif','LoopCount',Inf,'DelayTime',0.05);
        else
            imwrite(A,map,gifname,'gif','WriteMode','append','DelayTime',0.05);
        end

        subplot(2,1,2), delete([hd,hGeo,hGeof,hLin]);
    end
    delete([h0,h1]);
    sgn = -sgn;
end
