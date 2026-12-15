function [] = plot_sst(SST, dist_type, varargin)
%PLOT_SST  Visualize shapes colored by a manifold distance metric.
%
%   PLOT_SST(SST, DIST_TYPE) plots the shapes in SST colored by the
%   selected distance metric. Supports filled or outline rendering and
%   draws shapes largest-to-smallest to avoid occlusion.
%
%   PLOT_SST(SST, DIST_TYPE, FILL_FLAG) controls filled rendering when
%   FILL_FLAG is true (default) or outline-only when false.
%
%   Name-value options (after optional FILL_FLAG):
%     'FontSize'   - Axis label font size (default 16).
%     'LineWidth'  - Line width for shape outlines (default 2).
%     'IsOctave'   - Logical flag for Octave compatibility (default: auto).
%
%   See also:
%     mmd_plot_suite, plot_PGA_modes
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

N = size(SST.Xapprx, 3);

disp('Building SST visualization ...');
tic;

%% ---- Parse options ------------------------------------------------------
fill_flag = true;
opts = struct('FontSize', 16, 'LineWidth', 2, 'IsOctave', []);
k = 1;
while k <= numel(varargin)
    if islogical(varargin{k}) || (isnumeric(varargin{k}) && k == 1)
        fill_flag = logical(varargin{k});
        k = k + 1;
    elseif ischar(varargin{k}) && isfield(opts, varargin{k})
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
alpha_val = 1;
% plot largest to smallest
[~,ind_sort] = sort(prod(SST.evals,2),'descend');
for k = 1:N
    i = ind_sort(k);
    
    % close shape for viz and color by distance
    if strcmpi(dist_type,'Gr')
        if fill_flag && SST.clsd_cond
            hold on;
            fill([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)], SST.dGr(i), ...
            'FaceAlpha',alpha_val,'EdgeColor','none');
            % fill(SST.Xre(:,1,i), SST.Xre(:,2,i), SST.dGr(i), ...
            % 'FaceAlpha',1,'EdgeColor','w');
        else
            cmap = gcf().Colormap; hold on;
            cind = floor(255*SST.dGr/max(SST.dGr) + 1);
            plot([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)], ...
                'Color', cmap(cind(i),:),'LineWidth',opts.LineWidth);
        end
    elseif strcmpi(dist_type,'spd')
        if fill_flag && SST.clsd_cond
            hold on;
            fill([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2); SST.Xapprx(1,2)], SST.dSPD(i), ...
            'FaceAlpha',alpha_val,'EdgeColor','none');
        else
            cmap = gcf().Colormap; hold on;
            cind = floor(255*SST.dSPD/max(SST.dSPD) + 1);
            plot([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)], ...
                'Color', cmap(cind(i),:),'LineWidth',opts.LineWidth);
        end
    elseif strcmpi(dist_type,'prod')
        if fill_flag && SST.clsd_cond
            hold on;
            fill([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)], SST.dProd(i), ...
            'FaceAlpha',alpha_val,'EdgeColor','none');
            % fill(SST.Xre(:,1,i), SST.Xre(:,2,i), SST.dProd(i), ...
            % 'FaceAlpha',1,'EdgeColor','w');
        else
            cmap = gcf().Colormap; hold on;
            cind = floor(255*SST.dProd/max(SST.dProd) + 1);
            plot([SST.Xapprx(:,1,i); SST.Xapprx(1,1,i)], [SST.Xapprx(:,2,i); SST.Xapprx(1,2,i)], ...
                'Color', cmap(cind(i),:),'LineWidth',opts.LineWidth);
        end
    end
    % Plot original reparameterized shape
    plot([SST.Xre(:,1,i); SST.Xre(1,1,i)], [SST.Xre(:,2,i); SST.Xre(1,2,i)],'k');

    % monitor progress
    if mod(N - k,100) == 0
        disp(['... ', num2str(floor(100*k/N)),'% complete (',num2str(toc),' sec.)'])
    end

end
ax = gca; set(ax, 'Visible', 'off', 'FontSize', opts.FontSize);
axis equal; colorbar;