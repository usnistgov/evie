function BW = label_boundaries(L, keep_border)
%LABEL_BOUNDARIES  Thick boundary mask of a label image, border labels cleared first.
%
%   BW = LABEL_BOUNDARIES(L, KEEP_BORDER) marks every pixel that has a
%   4-neighbor with a different label, on both sides of each boundary: the
%   twin of scikit-image's find_boundaries(labels, mode='thick').  Unless
%   KEEP_BORDER is true, every label touching the image frame is first set to
%   background (0), as Python's clear_border does on the label image.
%
%   The order matters.  Clearing AFTER drawing, with imclearborder on the
%   boundary mask, removes the whole boundary network, which is one connected
%   set touching the frame, so 'watershed' with keep_border off returned no
%   shapes at all (fixed 2026-11-18).  Plain MATLAB, so it also runs under
%   Octave, which has no boundarymask.
%
%   Inputs:
%     L           - Label image (any numeric or logical matrix; 0 is
%                   background, as in MATLAB's watershed lines).
%     keep_border - Logical (default false).
%
%   Output:
%     BW          - Logical mask, size(L).
%
%   See also: grey_seg
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

if nargin < 2
    keep_border = false;
end

if ~keep_border
    frame = [L(1, :), L(end, :), L(:, 1)', L(:, end)'];
    frame = unique(frame(frame ~= 0));
    L(ismember(L, frame)) = 0;
end

BW = false(size(L));
dv = L(1:end-1, :) ~= L(2:end, :);          % vertical neighbors differ
dh = L(:, 1:end-1) ~= L(:, 2:end);          % horizontal neighbors differ
BW(1:end-1, :) = BW(1:end-1, :) | dv;
BW(2:end, :)   = BW(2:end, :)   | dv;
BW(:, 1:end-1) = BW(:, 1:end-1) | dh;
BW(:, 2:end)   = BW(:, 2:end)   | dh;

end
