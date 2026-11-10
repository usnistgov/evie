function v = fnval_octave(pp, x)
%FNVAL_OCTAVE  Octave-compatible wrapper for piecewise polynomial evaluation
%
% Evaluates a piecewise polynomial (pp-form) at given points.
%
% Syntax:
%   v = fnval_octave(pp, x)
%
% Inputs:
%   pp - Piecewise polynomial structure (from spline, csape, pchip, etc.)
%   x  - Points at which to evaluate the polynomial (scalar or vector)
%
% Outputs:
%   v - Values of the polynomial at x
%       For 1D: v is same size as x
%       For multi-dimensional (e.g., planar curves): v is D×N where D is
%       the dimension and N is the number of evaluation points
%
% Description:
%   This function is equivalent to MATLAB's fnval from the Spline Toolbox.
%   It uses Octave's built-in ppval function, which has the same
%   functionality.
%
% Notes:
%   - ppval and fnval are functionally identical in most cases
%   - Both evaluate pp-form structures
%   - The main difference is historical (different toolboxes)
%
% Examples:
%   % Create a spline and evaluate it
%   x = 0:0.1:2*pi;
%   y = sin(x);
%   pp = spline(x, y);
%
%   % Evaluate at new points
%   x_new = linspace(0, 2*pi, 100);
%   y_new = fnval_octave(pp, x_new);
%
% See also: ppval, csape_octave, fnder_octave
%
% Author: Claude Code (Octave compatibility wrapper)
% Created: 2026-01-25
% -------------------------------------------------------------------------

% Simply call ppval - they do the same thing
v = ppval(pp, x);

end
