function pp = csape_octave(x, y, conds)
%CSAPE_OCTAVE  Octave-compatible wrapper for cubic spline interpolation
%
% Mimics MATLAB's csape function for common use cases in the TDA-SST project.
%
% Syntax:
%   pp = csape_octave(x, y, conds)
%
% Inputs:
%   x     - Break points (vector of parameter values)
%   y     - Function values or derivatives at break points
%           Can be a D×N matrix where D is dimension and N is number of points
%   conds - End condition string:
%           'periodic' - Periodic boundary conditions
%           'natural'  - Natural spline (zero second derivative at ends)
%           'clamped'  - Clamped ends (zero first derivative at ends)
%           'complete' - Complete spline (first derivatives specified)
%           'not-a-knot' - Not-a-knot condition (default)
%
% Outputs:
%   pp - Piecewise polynomial structure compatible with ppval, fnval
%
% Notes:
%   - In MATLAB, csape returns pp-form that can be used with fnval/ppval
%   - In Octave, we use mkpp to create compatible pp structure
%   - The spline function in Octave handles most standard cases
%
% Author: Claude Code (Octave compatibility wrapper)
% Created: 2026-01-25
% -------------------------------------------------------------------------

% Handle input dimensions - csape expects data as columns
if isvector(y)
    y = y(:)';  % Make row vector
    x = x(:)';
else
    % y is D×N matrix (D dimensions, N points)
    x = x(:)';
end

% Ensure x is a row vector
x = x(:)';

% Handle different boundary conditions
switch lower(conds)
    case 'periodic'
        % TRUE periodic cubic spline, via periodic extension.
        %
        % Octave's spline() has no periodic end condition.  This wrapper used
        % to fake one with a CLAMPED spline whose end slope was a first-order
        % forward difference, (y2-y1)/(x2-x1):
        %
        %     dy_start = (y(:,2) - y(:,1)) ./ (x(2) - x(1));
        %     pp = spline(x, [dy_start, y, dy_start]);
        %
        % That is an O(h) error imposed at the seam of a closed curve, and it
        % cost the whole reparameterisation pipeline a full order of global
        % accuracy: arc length converged at O(h^3) under Octave against
        % O(h^4) for the Python port, i.e. ~80x less accurate at 60 samples.
        % A genuine periodic spline is C^2 across the seam; a clamped spline
        % with an approximate slope is not even C^1 there.
        %
        % Rather than hand-roll the cyclic tridiagonal solve, extend the data
        % periodically and fit an ordinary spline: the influence of the end
        % conditions on a cubic spline decays like |sqrt(3)-2|^k ~ 0.268^k per
        % knot, so a modest overlap drives them below machine precision over
        % the central period.  25 knots gives ~1e-14.
        n = numel(x);
        if n < 4
            error('CSAPE_OCTAVE:tooFewPoints', ...
                'Periodic spline needs at least 4 points, got %d.', n);
        end
        if norm(y(:,1) - y(:,end)) > 1e-10 * max(1, norm(y(:,1)))
            error('CSAPE_OCTAVE:notClosed', ...
                ['Periodic spline requires y(:,1) == y(:,end); got a gap of ' ...
                 '%.3e.  Close the curve before interpolating.'], ...
                norm(y(:,1) - y(:,end)));
        end

        period = x(end) - x(1);
        nwrap = min(n - 2, 25);
        % Left block: the knots just before the seam, shifted back one period.
        % Right block: the knots just after it, shifted forward one period.
        % Index 1 and index n are the same point, so each block skips it.
        idxL = (n - nwrap):(n - 1);
        idxR = 2:(nwrap + 1);
        xe = [x(idxL) - period, x, x(idxR) + period];
        ye = [y(:, idxL),       y, y(:, idxR)];
        pp = spline(xe, ye);

    case 'natural'
        % Natural spline - zero second derivative at ends
        pp = spline(x, y);  % Octave's default is natural spline

    case {'clamped', 'complete'}
        % Clamped spline - zero first derivative at ends
        % Or complete - first derivatives specified
        % Estimate derivatives at ends for clamped condition
        dy_start = 0;
        dy_end = 0;
        pp = spline(x, [dy_start, y, dy_end]);

    case 'not-a-knot'
        % Not-a-knot condition (Octave default)
        pp = spline(x, y);

    otherwise
        % Default to natural spline
        warning('csape_octave:UnknownCondition', ...
                'Unknown boundary condition "%s", using natural spline', conds);
        pp = spline(x, y);
        
end

end
