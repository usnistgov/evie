function dpp = fnder_octave(pp, order)
%FNDER_OCTAVE  Octave-compatible wrapper for piecewise polynomial derivative
%
% Computes the derivative of a piecewise polynomial (pp-form).
%
% Syntax:
%   dpp = fnder_octave(pp)
%   dpp = fnder_octave(pp, order)
%
% Inputs:
%   pp    - Piecewise polynomial structure (from spline, csape, pchip, etc.)
%   order - Order of derivative (default: 1)
%           1 = first derivative, 2 = second derivative, etc.
%
% Outputs:
%   dpp - Piecewise polynomial structure representing the derivative
%
% Description:
%   For a piecewise polynomial with coefficients [a, b, c, d] representing
%   the cubic polynomial: a*x^3 + b*x^2 + c*x + d
%
%   The first derivative is: 3*a*x^2 + 2*b*x + c
%   with coefficients [3*a, 2*b, c]
%
%   The second derivative is: 6*a*x + 2*b
%   with coefficients [6*a, 2*b]
%
%   And so on...
%
% Notes:
%   - Works with pp structures from spline(), pchip(), csape_octave()
%   - Compatible with both MATLAB and Octave pp-form
%   - Handles multi-dimensional cases (for planar curves)
%
% Examples:
%   % Create a cubic spline
%   x = 0:0.1:2*pi;
%   y = sin(x);
%   pp = spline(x, y);
%
%   % Compute first derivative
%   dpp = fnder_octave(pp);
%   dy = ppval(dpp, x);
%
%   % Compute second derivative
%   ddpp = fnder_octave(pp, 2);
%   ddy = ppval(ddpp, x);
%
% Author: Claude Code (Octave compatibility wrapper)
% Created: 2026-01-25
% -------------------------------------------------------------------------

% Default to first derivative
if nargin < 2
    order = 1;
end

% Validate inputs
if order < 0 || order ~= round(order)
    error('fnder_octave:InvalidOrder', 'Derivative order must be a non-negative integer');
end

% If order is 0, return the original pp
if order == 0
    dpp = pp;
    return;
end

% Extract pp structure fields
breaks = pp.breaks;
coefs = pp.coefs;
pieces = pp.pieces;
pp_order = pp.order;
d = pp.dim;

% Check if we can compute the derivative
if order >= pp_order
    % Derivative of order >= polynomial order is zero
    warning('fnder_octave:ZeroDerivative', ...
            'Derivative order %d >= polynomial order %d, returning zero', order, pp_order);
    dcoefs = zeros(pieces * d, 1);
    dpp = struct('form', 'pp', 'breaks', breaks, 'coefs', dcoefs, ...
                 'pieces', pieces, 'order', 1, 'dim', d);
    return;
end

% Compute derivative coefficients
% For a polynomial of order n with coefficients [c1, c2, ..., cn]
% representing c1*x^(n-1) + c2*x^(n-2) + ... + cn
% The derivative is [(n-1)*c1, (n-2)*c2, ..., 1*c(n-1)]

dcoefs = coefs;
for k = 1:order
    current_order = size(dcoefs, 2);
    if current_order == 1
        % Derivative of constant is zero
        dcoefs = zeros(size(dcoefs, 1), 1);
        break;
    end

    % Compute derivative by multiplying coefficients by their powers
    % and dropping the last column (constant term disappears)
    powers = (current_order-1):-1:1;
    dcoefs = dcoefs(:, 1:end-1) .* repmat(powers, size(dcoefs, 1), 1);
end

% Create derivative pp structure
new_order = pp_order - order;
if new_order < 1
    new_order = 1;
    dcoefs = zeros(pieces * d, 1);
end

dpp = struct('form', 'pp', ...
             'breaks', breaks, ...
             'coefs', dcoefs, ...
             'pieces', pieces, ...
             'order', new_order, ...
             'dim', d);

end
