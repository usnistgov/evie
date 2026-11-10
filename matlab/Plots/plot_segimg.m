function plot_segimg(img_info, img_params, varargin)
%PLOT_SEGIMG  Display source images with segmented boundaries overlaid.
%
%   PLOT_SEGIMG(IMG_INFO, IMG_PARAMS) opens one figure per source image,
%   displays the grayscale image via imagesc, and overlays the extracted
%   boundaries in white.  At most 6 figures are created by default.
%
%   PLOT_SEGIMG(..., 'MaxPlot', N) caps the number of figures at N instead
%   of the default 6.  Images are plotted in the order they were read.
%
%   PLOT_SEGIMG(..., 'MaxPlot', 'all') plots every image.  If the total
%   exceeds 20, a confirmation prompt is shown before proceeding.
%
%   PLOT_SEGIMG(..., 'Colormap', CMAP) applies the specified colormap to
%   each figure.
%
%   Inputs:
%     img_info   - Cell array of per-image structs as returned by
%                  import_and_segment.  Each struct must contain:
%                    .img   - 2-D image matrix.
%                    .bnd   - Cell array of boundary polygons (N_i x 2).
%                    .dx    - Horizontal crop offset.
%                    .dy    - Vertical crop offset.
%                    .label - Group label string.
%                    .name  - Source filename string.
%     img_params - Segmentation parameter struct.  If it contains a
%                  .sub_reg field ([x1 y1; x2 y2]), axis limits are set
%                  to that sub-region.
%
%   Name-Value Parameters:
%     'MaxPlot'  - Maximum number of images to plot.  Accepts a positive
%                  integer or 'all' (default 6).
%     'Colormap' - Colormap matrix to apply (default: current colormap).
%
%   See also: import_and_segment, grey_seg
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% Parse optional arguments
max_plot = 6;
plot_all = false;
cmap     = [];
k = 1;
while k <= numel(varargin)
    if ischar(varargin{k}) || isstring(varargin{k})
        switch lower(char(varargin{k}))
            case 'maxplot'
                val = varargin{k+1};
                if ischar(val) || isstring(val)
                    if strcmpi(val, 'all')
                        plot_all = true;
                    else
                        error('plot_segimg:badMaxPlot', ...
                              'MaxPlot must be a positive integer or ''all''.');
                    end
                else
                    max_plot = val;
                end
                k = k + 2; continue
            case 'colormap'
                cmap = varargin{k+1}; k = k + 2; continue
            otherwise
                error('plot_segimg:unknownParam', 'Unknown parameter: %s', char(varargin{k}));
        end
    end
    k = k + 1;
end

%% Determine number of images to plot
N_img = numel(img_info);

if plot_all
    n_plot = N_img;
    if n_plot > 20
        warning('plot_segimg:manyFigures', ...
                'About to open %d figures.', n_plot);
        resp = input(sprintf('Plot all %d images? (y/n): ', n_plot), 's');
        if ~strcmpi(resp, 'y')
            disp('Aborted.');
            return
        end
    end
else
    n_plot = min(N_img, max_plot);
    if N_img > max_plot
        disp(['Only plotting first ', num2str(n_plot), ' of ', ...
              num2str(N_img), ' images...'])
    end
end

%% Plot
for k = 1:n_plot
    figure; imagesc(img_info{k}.img); hold on;
    axis equal tight;
    if ~isempty(cmap), colormap(cmap); end
    if isfield(img_params, 'sub_reg') && ~isempty(img_params.sub_reg)
        set(gca, 'XLim', img_params.sub_reg(:,1)', ...
                 'YLim', img_params.sub_reg(:,2)');
    end
    set(gca, 'Visible', 'off');
    for ii = 1:numel(img_info{k}.bnd)
        plot(img_info{k}.bnd{ii}(:,1) - img_info{k}.dx, ...
             abs(img_info{k}.bnd{ii}(:,2) - img_info{k}.dy), ...
             'w', 'LineWidth', 1);
    end
    title([img_info{k}.label, ' / ', img_info{k}.name]);
end

end
