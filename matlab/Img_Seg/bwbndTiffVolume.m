function [X] = bwbndTiffVolume(img, skp, img_params)
%BWBNDTIFFVOLUME  Segment a 3-D image volume slice-by-slice.
%
%   X = BWBNDTIFFVOLUME(IMG, SKP, IMG_PARAMS) iterates through the third
%   dimension of IMG with step size SKP. For each selected slice it calls
%   grey_seg to obtain a cell array of boundaries and aggregates them into
%   a single cell array X. Progress is displayed in the command window.
%
%   Inputs:
%     img        - 3-D image array (height x width x numSlices).
%     skp        - Integer step size for slicing (process every skp-th slice).
%     img_params - Structure passed to grey_seg containing segmentation
%                  parameters (e.g., type, scale, min_arc, tol_int).
%
%   Outputs:
%     X          - Cell array where each element is a boundary ensemble
%                  returned by grey_seg for a processed slice.
%
%   Example:
%     X = bwbndTiffVolume(vol, 2, img_params);
%
%   See also:
%     grey_seg, critEnsemble
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% preallocate
X = cell(0);

for i=1:skp:size(img,3)
    disp(['Segmenting slice ',num2str((i-1)/skp + 1),'/',num2str(length(1:skp:size(img,3))),'...'])
    Xcell = grey_seg(img(:,:,i),img_params);

    % aggregate boundaries
    if ~isempty(Xcell)
        X  = [X , Xcell];
    end
end