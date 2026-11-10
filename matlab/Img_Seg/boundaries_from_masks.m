function [bnd, labels] = boundaries_from_masks(masks, img_params, scale)
%BOUNDARIES_FROM_MASKS  Replay grey_seg's scale-dependent tail from cached masks.
%
%   [BND, LABELS] = BOUNDARIES_FROM_MASKS(MASKS, IMG_PARAMS, SCALE)
%   re-extracts boundary curves at smoothing scale SCALE from the binary
%   masks cached by IMPORT_AND_SEGMENT's optional 4th output.
%
%   .scale enters grey_seg in exactly one place: the final mask->boundary
%   extraction (maskLevelSet — the Gaussian-smoothed 0.5 level set of the
%   finished binary mask; bwboundaries when scale == 0).  Everything
%   upstream (I/O, cropping, thresholding, morphology) is scale-
%   independent, so replaying only this tail is BIT-IDENTICAL to a full
%   re-segmentation at SCALE, at a fraction of the cost.  Motivating case:
%   the mmdG2Image scale sweep, which previously re-segmented every image
%   at every scale.  Python twin: evie.img_seg.boundaries_from_masks /
%   evie.workflows.mmd_g2_image.build_sweep_cache.
%
%   Inputs:
%     masks      - Cell array from import_and_segment (one struct per
%                  grey_seg call, discovery order) with fields:
%                    .BW    - Binary mask exactly as extraction received it
%                             (post keep_border padding).
%                    .label - Group name for the boundaries of this mask.
%     img_params - Segmentation parameter struct (min_arc, tol_int,
%                  keep_border, chk_crit are read; .scale is IGNORED in
%                  favor of the SCALE argument).
%     scale      - Smoothing scale to extract at (>= 0; 0 = bwboundaries).
%
%   Outputs:
%     bnd    - 1xM cell array of boundary polygons across all masks, in the
%              same flat order import_and_segment would produce.
%     labels - 1xM cell array of group labels, aligned with bnd.
%
%   See also: import_and_segment, grey_seg, maskLevelSet, critEnsemble
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

keep_border = isfield(img_params,'keep_border') && img_params.keep_border;

bnd    = {};
labels = {};
for k = 1:numel(masks)
    BW = masks{k}.BW;

    % mirror grey_seg's extraction block exactly
    if scale > 0
        X = maskLevelSet(BW', scale);
    elseif scale == 0
        X = bwboundaries(BW);
    else
        error('boundaries_from_masks:badScale', ...
              'scale must be >= 0, got %g', scale);
    end

    if keep_border
        % subtract the 1-px pad offset (the cached BW is post-pad)
        for kk = 1:numel(X)
            if ~isempty(X{kk}); X{kk} = X{kk} - 1; end
        end
    end

    if ~isfield(img_params,'chk_crit') || img_params.chk_crit
        Xb = critEnsemble(X, img_params.min_arc, img_params.tol_int, 0);
    else
        Xb = X;
    end

    if ~isempty(Xb)
        bnd    = [bnd, Xb];                                      %#ok<AGROW>
        labels = [labels, repmat({masks{k}.label}, 1, numel(Xb))]; %#ok<AGROW>
    end
end

end
