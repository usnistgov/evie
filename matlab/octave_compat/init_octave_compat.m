function init_octave_compat()
%INIT_OCTAVE_COMPAT  Initialize Octave compatibility layer for TDA-SST
%
% This function sets up function wrappers to replace MATLAB-specific
% functions with Octave-compatible alternatives.
%
% Usage:
%   init_octave_compat()
%
% This function should be called at the beginning of any script that
% needs to run in both MATLAB and Octave.
%
% Functions replaced:
%   - csape  -> csape_octave  (cubic spline with end conditions)
%   - strel  -> strel_octave  (structuring elements for morphology)
%   - fnder  -> fnder_octave  (piecewise polynomial derivative)
%
% Author: Claude Code
% Created: 2026-01-25
% Updated: 2026-01-25 - Fixed path precedence for Octave built-ins
% -------------------------------------------------------------------------

% Detect if running in Octave
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;

if ~is_octave
    % Running in MATLAB - no compatibility layer needed
    fprintf('Running in MATLAB - compatibility layer not needed.\n');
    return;
end

fprintf('====================================================\n');
fprintf(' Initializing Octave Compatibility Layer\n');
fprintf('====================================================\n\n');

% Get the directory containing this script
compat_dir = fileparts(mfilename('fullpath'));

% STEP 1: Load required Octave packages FIRST
% (This adds their paths to the search path)
fprintf('Step 1: Loading required Octave packages...\n');
try
    pkg load image
    fprintf('  ✓ image package loaded\n');
catch
    warning('init_octave_compat:ImagePackage', ...
            'Could not load image package. Install with: pkg install -forge image');
end

try
    pkg load statistics
    fprintf('  ✓ statistics package loaded\n');
catch
    warning('init_octave_compat:StatisticsPackage', ...
            'Could not load statistics package. Install with: pkg install -forge statistics');
end
fprintf('\n');

% STEP 2: Add our compatibility directory at the VERY BEGINNING
% This ensures our wrappers override Octave's incomplete implementations
fprintf('Step 2: Adding compatibility wrappers to path...\n');

% Remove from path if already there (check first to avoid warnings)
if ~isempty(strfind(path, compat_dir))
    rmpath(compat_dir);
end

% Add to the very beginning - THIS IS CRITICAL
addpath(compat_dir, '-begin');
fprintf('  ✓ Compatibility directory added: %s\n', compat_dir);
fprintf('\n');

% STEP 3: Clear function cache to force Octave to re-resolve function locations
fprintf('Step 3: Clearing function cache...\n');
clear functions
rehash
fprintf('  ✓ Function cache cleared\n');
fprintf('\n');

% STEP 4: Verify our wrappers are found first
fprintf('Step 4: Verifying wrapper locations...\n');

% Check strel (use strfind for Octave compatibility instead of contains)
strel_path = which('strel');
if isempty(strel_path)
    fprintf('  ✗ strel NOT FOUND!\n');
elseif ~isempty(strfind(strel_path, 'octave_compat'))
    fprintf('  ✓ strel wrapper ACTIVE\n');
    fprintf('    Location: %s\n', strel_path);
else
    fprintf('  WARNING: strel in pkg image!\n');
    fprintf('    Found: %s\n', strel_path);
    fprintf('    grey_seg() will use: octave_compat/strel_octave.m\n');
end

% Check csape (use strfind for Octave compatibility instead of contains)
csape_path = which('csape');
if isempty(csape_path)
    fprintf('  ! csape not found (may not exist in base Octave - OK)\n');
elseif ~isempty(strfind(csape_path, 'octave_compat'))
    fprintf('  ✓ csape wrapper ACTIVE\n');
    fprintf('    Location: %s\n', csape_path);
end

% Check fnder (use strfind for Octave compatibility instead of contains)
fnder_path = which('fnder');
if isempty(fnder_path)
    fprintf('  ! fnder not found (may not exist in base Octave - OK)\n');
elseif ~isempty(strfind(fnder_path, 'octave_compat'))
    fprintf('  ✓ fnder wrapper ACTIVE\n');
    fprintf('    Location: %s\n', fnder_path);
end

fprintf('\n====================================================\n');
fprintf(' Compatibility layer initialized\n');
fprintf('====================================================\n\n');

end
