function [t, plt_index] = plot_PGA_modes(X0, U_r, Nplt, varargin)
%PLOT_PGA_MODES  Visualize the first Nplt principal geodesic analysis modes.
%
%   [T, PLT_INDEX] = PLOT_PGA_MODES(X0, U_R, NPLT) visualizes the first
%   NPLT PGA modes around the Karcher mean shape X0. Computes normal
%   vectors, builds tile visualizations, and reports a Lipschitz constant
%   approximated via chebfun for each mode.
%
%   Name-value options:
%     'FontSize'   - Axis label font size (default 16).
%     'LineWidth'  - Line width for shape outlines (default 1).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     Gr_exp, bndplot, plot_sst
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% ---- Parse options ------------------------------------------------------
opts = struct('FontSize', 16, 'LineWidth', 1, 'IsOctave', []);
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

% chebfun is MATLAB-only
has_cheb = ~opts.IsOctave && exist('chebfun', 'file') ~= 0;

% infer number of landmarks and number of PGA modes
n = size(X0,1); r = size(U_r,2);
if r < Nplt, Nplt = r; end

% skip some landmarks if there are too many for visualization
if n >= 250
    sub = floor(n/150);
else
    sub = 1;
end

% reshape tangent vectors
for i=1:Nplt
    Tcoord(:,:,i) = reshape((U_r(:,i)),n,2);
end

%% compute normal vectors of X0
if has_cheb
    [~,~,~,~,~,c] = planar_reparam(X0,n,'cheb');
    nml = (diff(c,1)*[0 1;-1 0]);
    norm_val = sqrt(sum(diff(c,1).^2,2));
    unml = nml(linspace(-1,1,n)')./repmat(norm_val(linspace(-1,1,n)'),1,2);
else
    % fallback: finite-difference normals
    dX = [diff(X0,1,1); X0(1,:)-X0(end,:)];
    norm_val = sqrt(sum(dX.^2,2));
    unml = (dX./repmat(norm_val,1,2))*[0 1;-1 0];
end

%% build visualization
fig = gcf;
if opts.IsOctave
    % Octave lacks tiledlayout — use subplot
    Ncols = ceil(sqrt(Nplt));
    Nrows = ceil(Nplt / Ncols);
    t = [];
    subplot(Nrows, Ncols, 1);
else
    t = tiledlayout('flow'); t.TileSpacing = 'compact';
    t.Padding = 'compact'; nexttile;
end
plt_index = zeros(Nplt,1);

disp('Building modes visualization ...');
tic;
for i=1:Nplt
    PGA_fwd = Gr_exp(0.1,X0,Tcoord(:,:,i));

    if has_cheb
        [~,~,~,~,~,V] = planar_reparam(Tcoord(:,:,i),n,'cheb');
        % Lipschitz constant
        Lips = abs(diff(V));
        plt_index(i) = max(vecnorm(Lips(linspace(-1,1,n)'),2,2));
    end

    bndplot(fig,X0(:,1),X0(:,2),sum(unml.*Tcoord(:,:,i),2));
    colorbar; axis equal; hold on;
    plot(PGA_fwd(:,1),PGA_fwd(:,2),'k','LineWidth',opts.LineWidth);
    set(gca, 'Visible', 'off');
    if i < Nplt
        if opts.IsOctave
            subplot(Nrows, Ncols, i+1);
        else
            nexttile;
        end
    end
    % monitor progress
    disp(['... ', num2str(floor(100*i/Nplt)),'% complete (',num2str(toc),' sec.)'])
end
set(gca, 'Visible', 'off');