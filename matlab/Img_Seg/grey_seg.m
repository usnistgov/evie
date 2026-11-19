function [bnd, diff_x, diff_y, BW] = grey_seg(img, img_params)
%GREY_SEG  Segment a grayscale image slice using configurable methods.
%
%   [BND, DIFF_X, DIFF_Y] = GREY_SEG(IMG, IMG_PARAMS) optionally crops the
%   input image, applies the selected segmentation method, optionally
%   smooths the binary mask with a Gaussian level-set (maskLevelSet), and
%   finally filters the resulting contours using critEnsemble. Offsets are
%   returned to allow downstream registration of the segmented boundaries
%   to the original image space.
%
%   [BND, DIFF_X, DIFF_Y, BW] = GREY_SEG(...) also returns the binary mask
%   exactly as boundary extraction received it (post keep_border padding).
%   The mask is SCALE-INDEPENDENT — .scale enters only the maskLevelSet
%   extraction below — so a scale sweep can cache BW once and replay the
%   extraction tail per scale via boundaries_from_masks (bit-identical to
%   re-segmenting; Python twin: grey_seg(mask_out=...)).
%
%   Inputs:
%     img        - 2-D grayscale image (matrix of intensity values).
%     img_params - Structure containing segmentation parameters:
%                    .type    - String specifying the segmentation method:
%                                 'morph'      - Morphological top-hat + erosion.
%                                 'watershed'  - Watershed on the complement.
%                                 'mask'       - Direct mask input (no processing).
%                                 'adapt'      - Adaptive thresholding.
%                                 'edge'       - Canny edge detection.
%                    .sub_reg - Optional 2x2 region to crop the image, as
%                                 two corner points [x1 y1; x2 y2] (1-based,
%                                 inclusive): rows y1:y2, columns x1:x2.
%                                 Python's sub_reg is laid out differently:
%                                 ((row_start, row_end), (col_start, col_end)).
%                    .scale   - Positive scalar for Gaussian-smoothed level-set
%                                 smoothing (0 disables smoothing).
%                    .min_arc - Minimum arc length for contour filtering.
%                    .tol_int - Tolerance for self-intersection detection.
%
%   Outputs:
%     bnd    - Cell array of boundary ensembles returned by critEnsemble.
%     diff_x - Horizontal offset introduced by optional cropping.
%     diff_y - Vertical offset introduced by optional cropping.
%
%   Example:
%     [bnd, dx, dy] = grey_seg(img, img_params);
%
%   See also:
%     critEnsemble, maskLevelSet, bwEnsemble
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

diff_x = 0; diff_y = 0;

% keep_border (default false): when true, shapes touching the image frame are
% retained (clear_border is skipped) and closed frame-hugging via a 1-px pad
% before tracing.  Default false keeps the historical behavior bit-identical.
keep_border = isfield(img_params,'keep_border') && img_params.keep_border;

% Empty counts as "no crop", not as a crop of nothing: the field being
% present but [] is how a caller says "the full frame" (Python's twin takes
% sub_reg=None for it).  Without the isempty test that lands on
% img_params.sub_reg(1,2) and dies as "out of bound 0".
if isfield(img_params,'sub_reg') && ~isempty(img_params.sub_reg)
    img = img(img_params.sub_reg(1,2):img_params.sub_reg(2,2),...
              img_params.sub_reg(1,1):img_params.sub_reg(2,1));
    diff_x = floor(size(img,2)/2) - floor(mean(img_params.sub_reg(:,1)));
    diff_y = floor(size(img,1)/2) - floor(mean(img_params.sub_reg(:,2)));
end

% morphology operations
if strcmpi(img_params.type,'morph')
    % Use strel_octave directly if in Octave (class precedence issue)
    is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
    if is_octave
        gimg = imtophat(img,strel_octave('disk',50));
        gimg = imerode(gimg,strel_octave('disk',2));
    else
        gimg = imtophat(img,strel('disk',50));
        gimg = imerode(gimg,strel('disk',2));
    end
    gimg = imadjust(gimg);
    BW = imbinarize(gimg);
    if ~keep_border; BW = imclearborder(BW); end

elseif strcmpi(img_params.type, 'watershed')
    gimg = imcomplement(img);
    L = watershed(gimg);
    % Clear the border-touching REGIONS first, then draw their boundaries,
    % as Python does.  imclearborder on the boundary mask removed the whole
    % boundary network, which always touches the frame: no shapes at all.
    BW = label_boundaries(L, keep_border);

% if reading a mask, assign data without morphology
elseif strcmpi(img_params.type,'mask')
    BW = img; if ~keep_border; BW = imclearborder(BW); end

% adapative thresholding
elseif strcmpi(img_params.type, 'adapt')
    BW = imbinarize(img, adaptthresh(imcomplement(img)));
    if ~keep_border; BW = imclearborder(BW); end

% edge detection
elseif strcmpi(img_params.type,'edge')
    % BW = edge(im2double(img,'indexed'),"Canny");
    BW = edge(img,"Canny");
    if ~keep_border; BW = imclearborder(BW); end

    % pp = csape({1:size(img,1), 1:size(img,2)}, BW);
    % xx = linspace(1,size(img,1),250); yy = linspace(1,size(img,2),250);
    % M = contourc(xx, yy, fnval(pp,{xx, yy})',[1 1]);
    % X = getcontourlines(M);

else
    % 'TF' (l1 trend-filtering) was removed 2026-08-30.  It wrapped verbatim
    % third-party code (Stanford l1_trend_filtering v0.7, Koh/Kim/Boyd 2007)
    % carrying no copyright or license notice, had exactly one caller and no
    % Python twin.  'super' was removed 2026-11-18: it never worked (its mask
    % became a cell array the steps below cannot take) and needed an
    % undocumented pixel_n.  Naming the valid types here means an old script
    % asking for either gets this message rather than an undefined-variable
    % error further down.
    error('grey_seg:unknownType', ...
          ['Unrecognized img_params.type ''%s''.  Valid types are: ' ...
           'morph, watershed, mask, adapt, edge.'], img_params.type);
end

% Border handling: when keep_border, pad the mask with a 1-px background ring
% so a frame-touching object traces as a closed, frame-hugging loop; the pad
% offset is removed from the contour coordinates afterwards.
if keep_border
    BW = padarray(BW, [1 1], 0, 'both');
end

% smooth version with Gaussian convolution to eliminate pixel steps
if isfield(img_params,'scale')
    if img_params.scale > 0
        X = maskLevelSet(BW',img_params.scale);
    elseif img_params.scale == 0
        % segment & check criteria for binarized ensemble
        X = bwboundaries(BW);
    end
else
    X = maskLevelSet(BW');
end

if keep_border
    % subtract the 1-px pad offset so coordinates align with the input image
    for kk = 1:numel(X)
        if ~isempty(X{kk}); X{kk} = X{kk} - 1; end
    end
end

% check curve criteria and return cell array of boundary landmarks
if isfield(img_params,'chk_crit')
    if img_params.chk_crit
        bnd = critEnsemble(X, img_params.min_arc, img_params.tol_int, 0);
    else
        bnd = X;
    end
else % default
    bnd = critEnsemble(X, img_params.min_arc, img_params.tol_int, 0);
end

end