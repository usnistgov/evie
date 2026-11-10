function se = strel_octave(shape, varargin)
%STREL_OCTAVE  Octave-compatible wrapper for creating structuring elements
%
% Mimics MATLAB's strel function for morphological operations.
%
% Syntax:
%   se = strel_octave('disk', radius)
%   se = strel_octave('square', width)
%   se = strel_octave('rectangle', [M N])
%   se = strel_octave('diamond', radius)
%   se = strel_octave('arbitrary', nhood)
%
% Inputs:
%   shape    - String specifying the shape:
%              'disk'      - Disk-shaped (circular) structuring element
%              'square'    - Square structuring element
%              'rectangle' - Rectangular structuring element
%              'diamond'   - Diamond-shaped structuring element
%              'arbitrary' - User-defined binary matrix
%   varargin - Shape-specific parameters (radius, width, etc.)
%
% Outputs:
%   se - Binary matrix representing the structuring element
%        In Octave, this is just a logical array (not an object like MATLAB)
%
% Examples:
%   se = strel_octave('disk', 5);         % 5-pixel radius disk
%   se = strel_octave('square', 3);       % 3×3 square
%   se = strel_octave('rectangle', [3 5]); % 3×5 rectangle
%   se = strel_octave('diamond', 2);      % Diamond with radius 2
%
% Notes:
%   - MATLAB's strel returns an object with methods (getnhood, etc.)
%   - Octave's image package may have some morphological functions that
%     accept binary matrices directly
%   - This wrapper returns simple binary matrices that work with imdilate,
%     imerode, imopen, imclose, imtophat, etc.
%
% Author: Claude Code (Octave compatibility wrapper)
% Created: 2026-01-25
% -------------------------------------------------------------------------

switch lower(shape)
    case 'disk'
        % Disk (circle) structuring element
        if nargin < 2
            error('strel_octave:MissingRadius', 'Disk requires radius parameter');
        end
        radius = varargin{1};

        % Create disk using distance from center
        [X, Y] = meshgrid(-radius:radius, -radius:radius);
        se = (X.^2 + Y.^2) <= radius^2;
        se = logical(se);

    case 'square'
        % Square structuring element
        if nargin < 2
            error('strel_octave:MissingWidth', 'Square requires width parameter');
        end
        width = varargin{1};
        se = true(width, width);

    case 'rectangle'
        % Rectangular structuring element
        if nargin < 2
            error('strel_octave:MissingSize', 'Rectangle requires [M N] size parameter');
        end
        sz = varargin{1};
        if numel(sz) == 1
            se = true(sz, sz);
        elseif numel(sz) == 2
            se = true(sz(1), sz(2));
        else
            error('strel_octave:InvalidSize', 'Rectangle size must be scalar or 2-element vector');
        end

    case 'diamond'
        % Diamond (rhombus) structuring element
        if nargin < 2
            error('strel_octave:MissingRadius', 'Diamond requires radius parameter');
        end
        radius = varargin{1};

        % Create diamond using Manhattan distance
        [X, Y] = meshgrid(-radius:radius, -radius:radius);
        se = (abs(X) + abs(Y)) <= radius;
        se = logical(se);

    case 'arbitrary'
        % User-defined structuring element
        if nargin < 2
            error('strel_octave:MissingNeighborhood', 'Arbitrary requires binary matrix parameter');
        end
        se = logical(varargin{1});

    case 'line'
        % Line structuring element
        if nargin < 3
            error('strel_octave:MissingLineParams', 'Line requires length and angle parameters');
        end
        len = varargin{1};
        angle = varargin{2};  % in degrees

        % Create line structuring element
        % Convert angle to radians
        theta = angle * pi / 180;

        % Create line endpoints
        dx = len * cos(theta);
        dy = len * sin(theta);

        % Create grid
        max_dim = ceil(max(abs([dx, dy]))) + 1;
        se = false(2*max_dim+1, 2*max_dim+1);

        % Draw line using Bresenham-like algorithm
        x0 = max_dim + 1;
        y0 = max_dim + 1;
        x1 = round(x0 + dx);
        y1 = round(y0 + dy);

        % Simple line drawing
        t = linspace(0, 1, max(abs(x1-x0), abs(y1-y0)) + 1);
        x = round(x0 + t * (x1 - x0));
        y = round(y0 + t * (y1 - y0));

        for i = 1:length(x)
            if x(i) >= 1 && x(i) <= size(se, 2) && y(i) >= 1 && y(i) <= size(se, 1)
                se(y(i), x(i)) = true;
            end
        end

        % Crop to minimal size
        [r, c] = find(se);
        se = se(min(r):max(r), min(c):max(c));

    case 'octagon'
        % Octagonal structuring element (approximation)
        if nargin < 2
            error('strel_octave:MissingRadius', 'Octagon requires radius parameter');
        end
        radius = varargin{1};

        % Approximate octagon using disk and square combination
        % This is a simplified version
        [X, Y] = meshgrid(-radius:radius, -radius:radius);
        se = (abs(X) + abs(Y) <= 1.5*radius) & (max(abs(X), abs(Y)) <= radius);
        se = logical(se);

    otherwise
        error('strel_octave:UnknownShape', 'Unknown structuring element shape: %s', shape);
end

end
