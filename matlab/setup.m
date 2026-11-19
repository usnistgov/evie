function [DATA_PATH, is_octave] = setup()
%SETUP  Configure project paths, clone external dependencies, init Octave compat.
%
%   [DATA_PATH, IS_OCTAVE] = SETUP() performs one-time environment
%   initialization:
%     1. Detects MATLAB vs Octave and loads the octave_compat wrapper
%        layer when running under Octave.
%     2. Clones chebfun and crameri into <repo>/external/ when they are
%        missing, each at a pinned commit; adds them to the END of the path.
%     3. Adds all project sub-modules (Planar_Curves, Grassmannian, SPD,
%        MMD, Plots, Img_Seg, Hypersphere) to the path.
%     4. Returns the data directory and whether this is Octave.
%
%   Outputs:
%     DATA_PATH - Character vector, <repo>/data.
%     is_octave - Logical, true under Octave; scripts use it to skip
%                 MATLAB-only features.
%
%   SETUP does not return a colormap.  Scripts choose one after calling it:
%     if exist('crameri', 'file'), cmap = crameri('lapaz');
%     else,                        cmap = gray(256);  end
%
%   Example:
%     [DATA_PATH, is_octave] = setup();
%
%   See also:
%     init_octave_compat
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% ---- directories ----------------------------------------------------------
matlabDir = fileparts(mfilename('fullpath'));   % matlab/
repoDir   = fullfile(matlabDir, '..');          % repo root

% ---- Octave compatibility layer ------------------------------------------
is_octave = exist('OCTAVE_VERSION', 'builtin') ~= 0;
if is_octave
    addpath(fullfile(matlabDir, 'octave_compat'));
    init_octave_compat();
    disp('Running in Octave mode...');
else
    disp('Running in MATLAB mode...');
end

% ---- external dependencies (clone if absent, at a pinned commit) -----------
% Each dependency is fetched at a FIXED commit and checked before use.  Cloning
% a default branch would run whatever that repository held on the day of the
% clone: a compromised upstream, or merely a breaking commit, would reach every
% new user.  They go on the END of the path, so they can never shadow a
% built-in or a project function.  To move a pin, review the upstream changes,
% then update the commit here.  (The "# pragma" markers tell the secret
% scanner these are public commit hashes; it does not read % comments.)
extDir = fullfile(repoDir, 'external');
if exist(extDir, 'dir') ~= 7
    mkdir(extDir);
end

deps = {
    'chebfun', 'https://github.com/chebfun/chebfun.git',     '7574c77680d7e82b79626300bf255498271a72df';  % # pragma: allowlist secret
    'crameri', 'https://github.com/chadagreene/crameri.git', 'd704f7531ac3742e5a64b80c1cc560cd4d7e270c';  % # pragma: allowlist secret
};

for k = 1:size(deps, 1)
    [name, url, pin] = deps{k,:};
    dest = fullfile(extDir, name);
    if exist(dest, 'dir') ~= 7
        fprintf('Cloning %s at %s ...\n', name, pin(1:7));
        ok = system(sprintf('git clone --quiet "%s" "%s"', url, dest)) == 0 && ...
             system(sprintf('git -C "%s" checkout --quiet %s', dest, pin)) == 0;
        if ~ok
            if exist(dest, 'dir') == 7
                rmdir(dest, 's');       % never leave a clone at an unchecked commit
            end
            warning('setup:clone', 'could not fetch %s at %s; continuing without it', ...
                    name, pin(1:7));
            continue;
        end
    end
    [st, head] = system(sprintf('git -C "%s" rev-parse HEAD', dest));
    head = strtrim(head);
    if st ~= 0 || ~strcmp(head, pin)
        warning('setup:pin', ['%s is not at the pinned commit %s (found %s). It ' ...
                 'already existed, so it is used as is; delete %s to fetch the ' ...
                 'pinned version.'], name, pin(1:7), head, dest);
    end
    addpath(dest, '-end');
end

% ---- project sub-modules --------------------------------------------------
modules = {'Planar_Curves', 'Grassmannian', 'SPD', 'MMD', 'Plots', 'Img_Seg', ...
           'Hypersphere'};
for k = 1:numel(modules)
    modPath = fullfile(matlabDir, modules{k});
    if exist(modPath, 'dir') == 7
        addpath(modPath);
    end
end

% ---- application-specific path extensions (app branches override this) ----
app_setup_file = fullfile(matlabDir, 'app_setup.m');
if exist(app_setup_file, 'file') == 2
    run(app_setup_file);
end

% ---- DATA_PATH (anchored to repo root, works from any working directory) -
DATA_PATH = fullfile(repoDir, 'data');

fprintf('Setup complete.\n');
end
