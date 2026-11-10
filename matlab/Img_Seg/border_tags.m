function [touches, fracs] = border_tags(img_info, img_params)
%BORDER_TAGS  Per-shape border tags for a segmented ensemble.
%
%   [TOUCHES, FRACS] = BORDER_TAGS(IMG_INFO, IMG_PARAMS) returns, for every
%   boundary in the ensemble, a logical TOUCHES (does the boundary lie on the
%   image frame?) and a numeric FRACS (fraction of the boundary's arc length
%   that runs along the frame).  The outputs are column vectors aligned with
%   the concatenation of IMG_INFO{k}.bnd, which equals the global boundary
%   order returned by import_and_segment.
%
%   Tags are computed against the *cropped* frame extent (the coordinate
%   system the boundaries live in), derived from each image and the optional
%   IMG_PARAMS.sub_reg crop, so they are correct even when cropping is active.
%
%   This is the MATLAB twin of evie.workflows.compute_border_tags and is used
%   by the keep_border path of G2Image / mmdG2Image to surface and thread
%   boundary clipping into the SST.
%
%   See also: grey_seg, import_and_segment
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

touches = [];
fracs   = [];

has_sub = isfield(img_params, 'sub_reg') && ~isempty(img_params.sub_reg);

for k = 1:numel(img_info)
    info = img_info{k};
    if has_sub
        % sub_reg rows are [x1 y1; x2 y2] (col then row), matching grey_seg.
        W = img_params.sub_reg(2,1) - img_params.sub_reg(1,1) + 1;
        H = img_params.sub_reg(2,2) - img_params.sub_reg(1,2) + 1;
    else
        H = size(info.img, 1);
        W = size(info.img, 2);
    end

    for j = 1:numel(info.bnd)
        [t, f] = frame_metrics(info.bnd{j}, H, W);
        touches(end+1, 1) = t;   %#ok<AGROW>
        fracs(end+1, 1)   = f;   %#ok<AGROW>
    end
end

touches = logical(touches);

% Frame-fraction warning (mirrors evie _boundary_meta): flag heavily-clipped
% shapes whose synthetic frame segment dominates their boundary.
warn_thr = 0.15;
if isfield(img_params, 'frame_frac_warn')
    warn_thr = img_params.frame_frac_warn;
end
heavy = sum(fracs > warn_thr);
if heavy > 0
    warning('border_tags:frameFraction', ...
            ['%d kept shape(s) have more than %.0f%% of their boundary on ', ...
             'the image frame (synthetic edge, not true silhouette geometry).'], ...
            heavy, 100*warn_thr);
end

end % border_tags

% -------------------------------------------------------------------------

function [t, f] = frame_metrics(c, H, W)
%FRAME_METRICS  (touches_border, frame_frac) for one contour c = [x y].
tol = 1.5;   % px; covers the ~0.5-px iso-contour inset + 1-px pad offset
if isempty(c)
    t = false; f = 0; return
end
x = c(:,1);
y = c(:,2);
on = (x <= tol) | (x >= W - tol) | (y <= tol) | (y >= H - tol);
t  = any(on);
if ~t
    f = 0; return
end
seg   = sqrt(sum(diff(c, 1, 1).^2, 2));
total = sum(seg);
if total <= 0
    f = 0; return
end
both = on(1:end-1) & on(2:end);
f = sum(seg(both)) / total;

end % frame_metrics
