function n_fail = check_sweep_mask_parity(img_dir, scales_t)
%CHECK_SWEEP_MASK_PARITY  Verify mask-cache replay == full re-segmentation.
%
%   N_FAIL = CHECK_SWEEP_MASK_PARITY() checks, at several smoothing scales,
%   that BOUNDARIES_FROM_MASKS (segment once, replay the mask->boundary
%   extraction tail per scale) reproduces IMPORT_AND_SEGMENT (full
%   re-segmentation at that scale) BIT-IDENTICALLY — boundaries and labels.
%   This is the MATLAB/Octave twin of Python's TestSweepMaskCache and the
%   correctness gate for the mmdG2Image scale-sweep fast path.
%
%   Runs two configs: morph, and morph + keep_border (exercising the 1-px
%   pad offset replay).  Prints a PASS/FAIL table; returns the number of
%   failures (0 = all pass).  Octave-compatible.
%
%   CHECK_SWEEP_MASK_PARITY(IMG_DIR, SCALES) overrides the image directory
%   (default: <repo>/data/battery_images) and the scale set ([0 2 4.5]).
%
%   See also: boundaries_from_masks, import_and_segment, grey_seg
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: Img_Seg/ -> matlab/ on path, then setup() (EBC script pattern)
addpath(fileparts(fileparts(mfilename('fullpath'))));
DATA_PATH = setup();

if nargin < 1 || isempty(img_dir)
    % MPEG7 rather than battery_images: this gate needs a dataset that any
    % clone can obtain for itself.  The silhouettes are not committed -- no
    % license accompanies CE-Shape-1 -- but scripts/fetch_mpeg7.sh retrieves
    % them from the origin, and battery imagery has no such route.
    img_dir = fullfile(DATA_PATH, 'MPEG7');
end
if nargin < 2 || isempty(scales_t)
    scales_t = [0 2 4.5];
end

% Skip, don't error, when the images have not been fetched.  This gate ships,
% so a fresh clone has data/MPEG7/README.md but no PNGs until the script runs;
% a missing optional dataset is not a parity failure.
if ~local_has_images(img_dir)
    fprintf('SKIP: no images found under %s\n', img_dir);
    fprintf('      fetch them first:  ./scripts/fetch_mpeg7.sh\n');
    n_fail = 0;
    return;
end

base.type = 'morph'; base.min_arc = 20; base.tol_int = 1e-8;
kb = base; kb.keep_border = true;
configs = {base, kb};

n_fail = 0;
for c = 1:numel(configs)
    img_params = configs{c};
    has_kb = isfield(img_params,'keep_border') && img_params.keep_border;
    fprintf('--- config %d (type=%s, keep_border=%d) ---\n', ...
            c, img_params.type, has_kb);

    % fast path: segment ONCE, cache the scale-independent masks
    img_params.scale = scales_t(1);
    [~, ~, ~, masks] = import_and_segment(img_dir, img_params);
    fprintf('cache: %d masks\n', numel(masks));

    for s = scales_t
        img_params.scale = s;
        [bnd_slow, lab_slow] = import_and_segment(img_dir, img_params);
        [bnd_fast, lab_fast] = boundaries_from_masks(masks, img_params, s);

        ok = (numel(bnd_fast) == numel(bnd_slow)) ...
             && isequal(lab_fast, lab_slow);
        if ok
            for j = 1:numel(bnd_slow)
                if ~isequal(bnd_fast{j}, bnd_slow{j}); ok = false; break; end
            end
        end
        if ok
            verdict = 'PASS';
        else
            verdict = 'FAIL'; n_fail = n_fail + 1;
        end
        fprintf('scale %4.1f: %4d shapes (fast) vs %4d (slow) -> %s\n', ...
                s, numel(bnd_fast), numel(bnd_slow), verdict);
    end
end

if n_fail == 0
    fprintf('\nPASS - mask replay is bit-identical to re-segmentation\n');
else
    fprintf('\n%d FAILURES\n', n_fail);
end

end


function tf = local_has_images(img_dir)
%LOCAL_HAS_IMAGES  True if IMG_DIR holds at least one image, at any depth.
%   A subfunction, not a nested one: Octave has no nested functions.  Octave's
%   dir() can also return [] rather than an empty struct, hence the isstruct
%   guards below.
tf = false;
if exist(img_dir, 'dir') ~= 7
    return;
end
exts = {'*.png', '*.tif', '*.tiff', '*.jpg', '*.jpeg', '*.bmp'};
roots = {img_dir};

% One level of subdirectories is enough: ensemble labels are subdirectory
% names, so images sit either at the top or one level down.
d = dir(img_dir);
if isstruct(d) && numel(d) > 0
    for k = 1:numel(d)
        if d(k).isdir && ~strcmp(d(k).name, '.') && ~strcmp(d(k).name, '..')
            roots{end+1} = fullfile(img_dir, d(k).name);  %#ok<AGROW>
        end
    end
end

for r = 1:numel(roots)
    for e = 1:numel(exts)
        f = dir(fullfile(roots{r}, exts{e}));
        if isstruct(f) && numel(f) > 0
            tf = true;
            return;
        end
    end
end

end
