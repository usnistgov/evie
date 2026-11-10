function p = temporal_params(S)
%TEMPORAL_PARAMS  Segmentation settings for the two-sample demo set.
%
%   data/sun_temporal holds the same SDO/AIA 193 channel on two dates, one
%   subdirectory each.  Same instrument, same channel, different day: the
%   contrast is physical and its answer is genuinely open.
%
%   ⚠ min_arc is raised FAR above the single-image default, and that is the
%   whole point.  At the default these 2048^2 frames yield hundreds of
%   five-pixel specks, and every ensemble statistic then describes noise
%   rather than solar structure.  At 200 the surviving curves are
%   coronal-hole and active-region boundaries -- which is what the pipeline
%   is meant to be comparing.
%
%   Measured on this surface: min_arc = 200 gives 100 curves for 2026-08-29
%   (two frames) and 39 for 2026-08-30 (one), in about 59 s.  The Python twin
%   reports 117 and 66 on the same data -- larger because it exposes
%   morph_radius and the examples set it to 20, where grey_seg.m hard-codes
%   strel('disk',50).  That gap is the documented parity divergence, not a
%   disagreement about the data.
%
%   Returns a params struct; S comes from shared_setup().

    p = S.img_params;
    p.type    = 'morph';
    p.scale   = 5;
    p.min_arc = 200;
    p.tol_int = 1e-8;
end
