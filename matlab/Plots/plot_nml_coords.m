function fig = plot_nml_coords(T, U_r, X0, Nr, Ng, Nt)
%PLOT_NML_COORDS  Plot normal-coordinate grids and piecewise geodesic paths.
%
%   FIG = PLOT_NML_COORDS(T, U_R, X0, NR, NG, NT) plots normal-coordinate
%   grids, the convex hull of the data, and piecewise geodesic paths on
%   the Grassmannian manifold. Visualizes radial walks and geodesic sweeps
%   around polar coordinates in the first two normal-coordinate directions.
%
%   Inputs:
%     T   - 2-by-N matrix of normal coordinates.
%     U_r - Basis matrix for reconstruction (2n x r).
%     X0  - Reference shape (n x 2 landmarks matrix at the Karcher mean).
%     Nr  - Number of radial discretization steps.
%     Ng  - Number of angular discretization steps.
%     Nt  - Number of points for each geodesic sweep.
%
%   Outputs:
%     fig - Figure handle containing the normal-coordinate visualization.
%
%   Example:
%     fig = plot_nml_coords(T, U_r, X0, 50, 60, 30);
%
%   See also:
%     plot_radial_walk, Gr_exp, Gr_logmod
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
n_re = size(X0,1);

% computre radial magnitude of first two normal coordinates
r_data = sqrt(sum(T(1:2,:).^2,1));

% compute a convex hull
ch = convhull(T(1,:),T(2,:));

% determine maximum and minimum radius
rmax = max(r_data); rmin = min(r_data);

% discretize radius and angle
[R, Ang] = meshgrid(linspace(rmin,rmax,Nr),linspace(0,2*pi,Ng+1));
% discretize geodesic sweep
t = linspace(0,1,Nt);

% duplicate the last coordinate as the first
R = [R; R(1,:)]; Ang = [Ang; Ang(1,:)];

% plot initial grid 
scatter(T(1,:), T(2,:),5,'o');
axis equal; hold on;
xlabel('$$t_1$$','Interpreter','latex'); ylabel('$$t_2$$','Interpreter','latex');
scatter(R(:).*cos(Ang(:)), R(:).*sin(Ang(:)),20,'filled','MarkerFaceColor',[0.75,0.75,0.75]); 
plot(R'.*cos(Ang'), R'.*sin(Ang'),'--','Color',[0.75,0.75,0.75])
plot(R.*cos(Ang), R.*sin(Ang),'--','Color',[0.75,0.75,0.75])
% convexity-radius boundary pi/4 (the cut threshold; the injectivity radius is pi/2)
plot(pi/4*cos(linspace(0,2*pi,100)), pi/4*sin(linspace(0,2*pi,100)),'k','LineWidth',2)

% build piecewise geodesic paths around polar coords
ng=Ng;
for j=1:Nr
    for i=1:ng
        Tgeo1 = [R(i,j).*cos(Ang(i,j)); R(i,j)*sin(Ang(i,j))];
        Tgeo2 = [R(i+1,j).*cos(Ang(i+1,j)); R(i+1,j)*sin(Ang(i+1,j))];
        % starting LA standardized shape
        Pij = Gr_exp(1,X0,reshape(U_r(:,1:2)*Tgeo1,n_re,2));
        % direction to next LA standardized shape
        Hij = Gr_logmod(Pij,Gr_exp(1,X0,reshape(U_r(:,1:2)*Tgeo2,n_re,2)));
        % sweep coordinates
        Tswp = zeros(2,Nt);
        for k=1:Nt
            Tswp(:,k) = U_r(:,1:2)'*reshape(Gr_logmod(X0,Gr_exp(t(k),Pij,Hij)),2*n_re,1);
        end
        plot(Tswp(1,:),Tswp(2,:),'-','Color',[0.75,0.75,0.75]);
    end
end

% build piecewise geodesic paths around hull
plot( T(1,ch)',T(2,ch)','k--','MarkerSize',10);
for j=1:length(ch)-1
    i=j+1;
    Tgeo1 = T(1:2,ch(j));
    Tgeo2 = T(1:2,ch(i));
    % starting LA standardized shape
    Pij = Gr_exp(1,X0,reshape(U_r(:,1:2)*Tgeo1,n_re,2));
    % direction to next LA standardized shape
    Hij = Gr_logmod(Pij,Gr_exp(1,X0,reshape(U_r(:,1:2)*Tgeo2,n_re,2)));
    % sweep coordinates
    Tswp = zeros(2,Nt);
    for k=1:Nt
        Tswp(:,k) = U_r(:,1:2)'*reshape(Gr_logmod(X0,Gr_exp(t(k),Pij,Hij)),2*n_re,1);
    end
    plot(Tswp(1,:),Tswp(2,:),'k-');
end