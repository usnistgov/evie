function [s_cell] = critEnsemble(X, min_arc, tol_int, min_area)
%CRITENSEMBLE  Filter contour ensembles based on geometric criteria.
%
%   S_CELL = CRITENSEMBLE(X, MIN_ARC, TOL_INT, MIN_AREA) iterates over the
%   input contour cell array X, discarding any contour that is not closed,
%   is shorter than MIN_ARC, has fewer than three points, self-intersects,
%   or encloses an area smaller than MIN_AREA. The remaining contours are
%   stored in S_CELL.
%
%   Inputs:
%     X        - Cell array of contours (each an Mx2 matrix of (x,y) points).
%     min_arc  - Minimum arc length (in pixels) required for a contour.
%     tol_int  - Tolerance for self-intersection detection (passed to
%                selfintersect).
%     min_area - Minimum enclosed area required for a contour.
%
%   Outputs:
%     s_cell   - Cell array of contours that satisfy all criteria, with
%                coordinates returned as [x y] (columns swapped from
%                bwboundaries).
%
%   Example:
%     s_cell = critEnsemble(X, 50, 1e-3, 100);
%
%   See also:
%     grey_seg, bwEnsemble, selfintersect
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

fprintf('%3d contours are extracted.\n',numel(X));

% preallocate
s_cell = cell(0);
kk=1;

fprintf('Check criteria...')

% A waitbar is a GRAPHICS object and this loop updates it once per contour.
% Headless that is pure cost, and under Octave's gnuplot toolkit -- the one
% headless printing requires -- it is a large one: every update forces a
% re-render.  Measured on 105 contours from a single 1025^2 mask, this
% function took 2.06 s under qt and 74.00 s under gnuplot, a 36x penalty in a
% routine that draws nothing.  bwboundaries, maskLevelSet and the numerics
% were unaffected, so the waitbar was the whole difference.
%
% Only show it when someone could actually watch it.  Results are unchanged
% either way -- the bar is the only thing this guard touches.
show_bar = local_gui_available();
if show_bar
    h = waitbar(0,'Checking curve criteria...');
end

for k=1:numel(X)
    % check if the contour is closed
    if ~isempty(X{k})
        if ( X{k}(1,1)== X{k}(end,1) ) && ( X{k}(1,2)== X{k}(end,2)  ) 
            Length = sum(vecnorm( diff( X{k} ,1) ,2,2));
            % Check for self intersection condition
            [self_int] = selfintersect(X{k},tol_int,'fast');
            % compute area
            area = polyarea(X{k}(:,1), X{k}(:,2));
            if (Length > min_arc) && (size(X{k},1) >= 3) && (self_int == 0) && (area > min_area)
                % permute component functions
                s_cell{kk} = [X{k}(:,2) X{k}(:,1)]; kk=kk+1;
            end
        end
    end
    if show_bar
        waitbar(k/numel(X),h);
    end
end
if show_bar
    delete(h);
end
N = numel(s_cell);
fprintf('%3d contours are closed, sufficient length, & not self-intersecting.\n',N);

end

% -------------------------------------------------------------------------

function tf = local_gui_available()
%LOCAL_GUI_AVAILABLE  True only when a person could actually see a waitbar.
%   Octave exposes isguirunning(); MATLAB answers with usejava('desktop'),
%   which is false under -nodisplay / -nojvm.  Anything unexpected counts as
%   headless: skipping a progress bar is always safe, drawing one is not.
    tf = false;
    try
        if exist('OCTAVE_VERSION', 'builtin') ~= 0
            tf = exist('isguirunning') ~= 0 && isguirunning();
        else
            tf = usejava('desktop');
        end
    catch
        tf = false;
    end
end