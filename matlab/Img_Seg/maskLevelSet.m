function [curves, phi] = maskLevelSet(mask, varargin)
%MASKLEVELSET  Compute the 0.5-level set of a Gaussian-smoothed binary mask.
%
%   [CURVES, PHI] = MASKLEVELSET(MASK) parses inputs, builds a Gaussian
%   kernel, smooths the binary mask, extracts the 0.5 iso-contour using
%   contourc, converts the contour matrix to a cell array of curves, and
%   optionally displays the result.
%
%   [CURVES, PHI] = MASKLEVELSET(MASK, SIGMA) specifies the standard
%   deviation of the Gaussian kernel.
%
%   [CURVES, PHI] = MASKLEVELSET(MASK, SIGMA, NAME, VALUE) specifies
%   additional options as name-value pairs.
%
%   Inputs:
%     mask    - Logical or numeric binary image (0/1). Non-binary values
%               are thresholded at 0.5 automatically.
%     sigma   - (Optional) Scalar or two-element vector specifying the
%               standard deviation of the isotropic Gaussian kernel
%               (default = 3).
%
%   Name-Value Inputs:
%     Display - Logical flag to plot the smoothed image and extracted
%               contour (default = false).
%
%   Outputs:
%     curves  - Cell array of closed curves returned by contourMatrixToCell.
%     phi     - Gaussian-smoothed image (double, values in [0,1]).
%
%   Example:
%     [X,Y]      = meshgrid(linspace(-2,2,400));
%     mask       = (X.^2+Y.^2 < 1) | ((X-1.2).^2+(Y-0.8).^2 < 0.5);
%     [C, phi]   = maskLevelSet(mask, 1.5, 'Display', true);
%
%   See also:
%     contourMatrixToCell, imgaussfilt, fspecial, contourc, bwboundaries
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov



% -------------------------------------------------------------------------
% Parse inputs
% -------------------------------------------------------------------------
p = inputParser;
addRequired(p,'mask', @(x) isnumeric(x) || islogical(x));
addOptional(p,'sigma',3, @(x) isnumeric(x) && (isscalar(x) || numel(x)==2));
addParameter(p,'Display',false, @(x) islogical(x)||isscalar(x));
parse(p,mask,varargin{:});

mask       = p.Results.mask;
sigma      = p.Results.sigma;
doDisplay  = logical(p.Results.Display);

% -------------------------------------------------------------------------
% 1) Prepare binary image
% -------------------------------------------------------------------------
mask = double(mask>0.5);          % enforce binary double in [0 1]

% -------------------------------------------------------------------------
% 2) Build Gaussian kernel
% -------------------------------------------------------------------------
if isscalar(sigma)
    ksz = ceil([sigma sigma]);
end
ksz = ksz + double(mod(ksz,2)==0);   % make odd
kernelSize = ksz;

% Generate kernel with fspecial (older versions) or imgaussfilt (newer)
% Using fspecial guarantees exact control over size.
h = fspecial('gaussian',kernelSize,sigma);

% -------------------------------------------------------------------------
% 3) Convolve mask with Gaussian kernel – this is the smoothed field φ
% -------------------------------------------------------------------------
phi = imfilter(mask,h,'replicate','conv');

% -------------------------------------------------------------------------
% 4) Extract the 0.5 iso‑contour with contourc
% -------------------------------------------------------------------------
C = contourc(phi,[0.5 0.5]);

% -------------------------------------------------------------------------
% 5) Convert contour matrix to cell array of closed curves
% -------------------------------------------------------------------------
curves = contourMatrixToCell(C);

% -------------------------------------------------------------------------
% Optional visualisation
% -------------------------------------------------------------------------
if doDisplay
    imagesc(phi); axis image off; colormap(gray); hold on;
    % contourc returns the same format as contour, so we just plot it:
    for i = 1:numel(curves)
        plot(curves{i}(:,1),curves{i}(:,2),'-r','LineWidth',2);
    end
    % title('0.5‑level set (red) on Gaussian‑smoothed mask');
    % colorbar;
end

end %---------------------------------------------------------------
