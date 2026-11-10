function [bnd, labels, img_info, masks, closed] = import_and_segment(img_dir, img_params)
%IMPORT_AND_SEGMENT  Auto-detect, import, and segment all images in a directory.
%
%   [BND, LABELS] = IMPORT_AND_SEGMENT(IMG_DIR, IMG_PARAMS) reads every
%   supported image from IMG_DIR, segments each one with grey_seg, and
%   returns the aggregated boundary cell array together with a matching
%   string label array.
%
%   [BND, LABELS, IMG_INFO] = IMPORT_AND_SEGMENT(...) also returns a cell
%   array of per-image structs for visualization (image, boundaries, and
%   crop offsets).
%
%   [BND, LABELS, IMG_INFO, MASKS] = IMPORT_AND_SEGMENT(...) also returns
%   the scale-independent binary masks: one cell per grey_seg call (image
%   or volume slice, discovery order), each a struct with fields .BW and
%   .label.  A scale sweep replays boundary extraction from these via
%   BOUNDARIES_FROM_MASKS instead of re-segmenting (masks are collected
%   for EVERY call — an image empty at this scale may be non-empty at
%   another).  Python twin: import_and_segment(mask_out=...).
%
%   If IMG_DIR contains subfolders, each subfolder is treated as a separate
%   group: the subfolder name becomes the label for every boundary
%   extracted from images inside it.  Files in the top-level directory
%   (alongside the subfolders) are collected under the label 'root'.
%   If IMG_DIR contains no subfolders, every image is assigned the label
%   derived from the directory name itself.
%
%   Supported formats:
%     2-D images : .tif, .tiff, .png, .jpg, .jpeg, .bmp  (via imread)
%     3-D volumes: .tif/.tiff when tiffreadVolume detects multiple frames
%
%   Inputs:
%     img_dir    - Absolute or relative path to the image directory.
%     img_params - Structure passed through to grey_seg.  Required fields:
%                    .type    - Segmentation method (see grey_seg).
%                    .scale   - Gaussian smoothing scale (0 = none).
%                    .min_arc - Minimum arc-length for boundary filtering.
%                    .tol_int - Self-intersection tolerance.
%                  Optional fields forwarded verbatim (sub_reg, pixel_n, …).
%                  Additional optional fields consumed here:
%                    .vol_skip  - Slice step for 3-D volumes (default 1).
%                    .vol_range - Two-element [lo hi] slice range (default
%                                 all slices).
%                    .rgb2gray  - If true, convert colour images to
%                                 grayscale before segmentation (default
%                                 true).
%                    .complement - If true, call imcomplement on each
%                                  image before segmentation (default
%                                  false).
%
%   Outputs:
%     bnd      - 1×M cell array of boundary polygons (each N_i×2).
%     labels   - 1×M cell array of character vectors.  labels{j} identifies
%                the group (subfolder name) that produced bnd{j}.
%     img_info - 1×K cell array of structs (one per source image file).
%                Each struct contains:
%                  .img   - Preprocessed grayscale image (before cropping).
%                  .bnd   - Cell array of boundaries from this image.
%                  .dx    - Horizontal crop offset from grey_seg.
%                  .dy    - Vertical crop offset from grey_seg.
%                  .label - Group name (subfolder or directory name).
%                  .name  - Source filename (without extension).
%
%   Example – flat directory:
%     img_params.type = 'morph'; img_params.scale = 2;
%     img_params.min_arc = 5;    img_params.tol_int = 1e-8;
%     [bnd, labels] = import_and_segment('/data/battery/glaws', img_params);
%
%   Example – directory with subfolders 'new' and 'old':
%     [bnd, labels] = import_and_segment('/data/battery', img_params);
%     % labels entries will be 'new' or 'old'
%
%   See also: grey_seg, critEnsemble, bwbndTiffVolume, tiffreadVolume
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% Validate inputs
if ~isfolder(img_dir)
    error('import_and_segment:badDir', 'Directory not found: %s', img_dir);
end
if ~isfield(img_params, 'type')
    error('import_and_segment:missingType', 'img_params.type is required.');
end

%% Parse optional parameters with defaults
vol_skip  = parse_field(img_params, 'vol_skip',  1);
vol_range = parse_field(img_params, 'vol_range', []);
do_gray   = parse_field(img_params, 'rgb2gray',  true);
do_compl  = parse_field(img_params, 'complement', false);

%% Supported file extensions
img_exts   = {'.tif','.tiff','.png','.jpg','.jpeg','.bmp'};
curve_exts = {'.csv','.mat'};

%% Modality gate
% Curve ensembles are a second *input modality*, not another image format: the
% shapes arrive already traced, so nothing is segmented.  Dispatching here --
% the one place every consumer derives its file list from -- keeps preview,
% subsetting and scale sweeps agreeing on what the dataset is.
%
% Python twin: evie.img_seg.image_io._classify_modality.
modality = classify_modality(img_dir, img_exts, curve_exts);
if strcmp(modality, 'curves')
    [bnd, labels, img_info, closed] = import_curve_ensemble(img_dir, curve_exts, nargout);
    masks = {};
    return
end
closed = [];   % images: every boundary is closed by construction

%% Discover directory structure
entries = dir(img_dir);
subdirs = entries([entries.isdir]);
subdirs = subdirs(~ismember({subdirs.name}, {'.','..'}));

bnd      = {};
labels   = {};
img_info = {};
masks    = {};
collect_masks = nargout > 3;   % mask caching costs memory; only on request

if isempty(subdirs)
    % --- Flat directory: everything shares one label ----------------------
    [~, group_name] = fileparts(img_dir);
    [bnd, labels, img_info, masks] = process_folder(img_dir, group_name, ...
                                  img_params, img_exts, ...
                                  vol_skip, vol_range, do_gray, do_compl, ...
                                  collect_masks);
else
    % --- Subfolders present: each subfolder is a group --------------------
    % Also process any loose files in the top-level directory
    top_files = list_supported_files(img_dir, img_exts);
    if ~isempty(top_files)
        [b, l, info, m] = process_folder(img_dir, 'root', ...
                           img_params, img_exts, ...
                           vol_skip, vol_range, do_gray, do_compl, ...
                           collect_masks);
        bnd      = [bnd, b];
        labels   = [labels, l];
        img_info = [img_info, info];
        masks    = [masks, m];
    end

    for k = 1:numel(subdirs)
        sub_path   = fullfile(img_dir, subdirs(k).name);
        group_name = subdirs(k).name;
        [b, l, info, m] = process_folder(sub_path, group_name, ...
                           img_params, img_exts, ...
                           vol_skip, vol_range, do_gray, do_compl, ...
                           collect_masks);
        bnd      = [bnd, b];
        labels   = [labels, l];
        img_info = [img_info, info];
        masks    = [masks, m];
    end
end

if isempty(bnd)
    warning('import_and_segment:noBoundaries', ...
            'No boundaries extracted from: %s', img_dir);
end

end % import_and_segment

% =========================================================================
%  LOCAL FUNCTIONS
% =========================================================================

function [bnd, labels, img_info, masks] = process_folder(folder, group_name, ...
                            img_params, img_exts, ...
                            vol_skip, vol_range, do_gray, do_compl, ...
                            collect_masks)
%PROCESS_FOLDER  Import and segment every supported file in one folder.

bnd      = {};
labels   = {};
img_info = {};
masks    = {};
files    = list_supported_files(folder, img_exts);

for k = 1:numel(files)
    fpath = fullfile(folder, files{k});
    [~, fname, fext] = fileparts(files{k});
    fext = lower(fext);

    disp(['Importing: ', files{k}]);

    % ----- Read image (auto-detect 2-D vs TIFF volume) --------------------
    img = try_read_image(fpath, fext, vol_range);
    if isempty(img)
        warning('import_and_segment:emptyRead', ...
                'Could not read %s, skipping.', files{k});
        continue
    end

    % ----- Pre-process ----------------------------------------------------
    img = preprocess(img, do_gray, do_compl);

    % ----- Segment --------------------------------------------------------
    dx = 0; dy = 0;
    if ndims(img) == 3 && size(img,3) > 4
        % 3-D volume: iterate slices
        [new_bnd, vol_masks] = segment_volume(img, img_params, vol_skip, ...
                                              collect_masks, group_name);
        if collect_masks
            masks = [masks, vol_masks]; %#ok<AGROW>
        end
        disp_img = img(:,:,1);  % representative slice for display
    else
        % Single 2-D image (or RGB that was already converted)
        if ndims(img) == 3 && size(img,3) == 3
            % Still RGB after preprocess (do_gray was false)
            img = rgb2gray(img);
        end
        if collect_masks
            [new_bnd, dx, dy, BWk] = grey_seg(img, img_params);
            % collected even when new_bnd is empty: this image may yield
            % boundaries at a different sweep scale
            masks{end+1} = struct('BW', BWk, 'label', group_name); %#ok<AGROW>
        else
            [new_bnd, dx, dy] = grey_seg(img, img_params);
        end
        disp_img = img;
    end

    if ~isempty(new_bnd)
        new_labels = repmat({group_name}, 1, numel(new_bnd));
        bnd    = [bnd, new_bnd];
        labels = [labels, new_labels];

        % collect per-image info for visualization
        info_k.img   = disp_img;
        info_k.bnd   = new_bnd;
        info_k.dx    = dx;
        info_k.dy    = dy;
        info_k.label = group_name;
        info_k.name  = fname;
        img_info{end+1} = info_k; %#ok<AGROW>
    end

    disp(['  -> ', num2str(numel(new_bnd)), ' boundaries from ', fname]);
end

end % process_folder

% -------------------------------------------------------------------------

function files = list_supported_files(folder, exts)
%LIST_SUPPORTED_FILES  Return cell array of filenames with matching extensions.
    files = {};
    for e = 1:numel(exts)
        d1 = dir(fullfile(folder, ['*', exts{e}]));
        d2 = dir(fullfile(folder, ['*', upper(exts{e})]));
        % In Octave, dir() on no matches can return [] or an empty struct
        % without fields. Process each result separately to avoid
        % concatenation issues and guard with numel > 0.
        if isstruct(d1) && numel(d1) > 0
            files = [files, {d1.name}]; %#ok<AGROW>
        end
        if isstruct(d2) && numel(d2) > 0
            files = [files, {d2.name}]; %#ok<AGROW>
        end
    end
    if numel(files) > 1
        % remove duplicates (case-insensitive filesystems) and sort
        [~, ia] = unique(lower(files));
        files = files(sort(ia));
    end
end

% -------------------------------------------------------------------------

function img = try_read_image(fpath, fext, vol_range)
%TRY_READ_IMAGE  Read a 2-D image or detect a multi-frame TIFF volume.
    img = [];
    if ismember(fext, {'.tif', '.tiff'})
        % Try reading as a volume first
        try
            info = imfinfo(fpath);
            if numel(info) > 1
                % Multi-frame TIFF
                img = tiffreadVolume(fpath);
                if ~isempty(vol_range)
                    lo = max(1, vol_range(1));
                    hi = min(size(img,3), vol_range(2));
                    img = img(:,:,lo:hi);
                end
                return
            end
        catch
            % fall through to imread
        end
    end
    % Standard single-frame read
    try
        img = imread(fpath);
    catch ME
        warning('import_and_segment:readFail', ...
                'imread failed for %s: %s', fpath, ME.message);
    end
end

% -------------------------------------------------------------------------

function img = preprocess(img, do_gray, do_compl)
%PREPROCESS  Optional grayscale conversion and complementing.
    if do_gray && ndims(img) == 3 && size(img,3) == 3
        % Octave's imread returns a BILEVEL png as 3-channel LOGICAL, which
        % passes the channel test above but which rgb2gray rejects outright
        % ("RGB of invalid data type 'logical'").  data/MPEG7 is exactly that
        % -- 40 bilevel silhouettes -- so the whole MATLAB path could not read
        % a dataset the repo ships and documents as a demo.
        %
        % Cast rather than special-case the conversion: for a logical RGB the
        % three channels are identical anyway, so any luminance weighting
        % gives the same answer, and uint8 keeps the 0/255 range grey_seg
        % expects.
        if islogical(img)
            img = uint8(img) * 255;
        end
        img = rgb2gray(img);
    elseif do_gray && islogical(img)
        % 2-D bilevel: no colour conversion needed, but downstream wants a
        % numeric intensity image, not a mask.
        img = uint8(img) * 255;
    end
    if do_compl
        img = imcomplement(img);
    end
end

% -------------------------------------------------------------------------

function [bnd, masks] = segment_volume(vol, img_params, skp, ...
                                       collect_masks, group_name)
%SEGMENT_VOLUME  Segment a 3-D volume slice-by-slice (like bwbndTiffVolume).
    bnd   = {};
    masks = {};
    n_slices = size(vol, 3);
    indices  = 1:skp:n_slices;
    for idx = 1:numel(indices)
        i = indices(idx);
        disp(['  Segmenting slice ', num2str(idx), '/', ...
              num2str(numel(indices)), '...']);
        slice = vol(:,:,i);
        if collect_masks
            [Xcell, ~, ~, BWk] = grey_seg(slice, img_params);
            % collected even when Xcell is empty (see process_folder note)
            masks{end+1} = struct('BW', BWk, 'label', group_name); %#ok<AGROW>
        else
            Xcell = grey_seg(slice, img_params);
        end
        if ~isempty(Xcell)
            bnd = [bnd, Xcell]; %#ok<AGROW>
        end
    end
end

% -------------------------------------------------------------------------

function modality = classify_modality(img_dir, img_exts, curve_exts)
%CLASSIFY_MODALITY  'grayscale' or 'curves' for a directory, refusing a mix.
%
%   Scans the top level and one level of subdirectories, since a subdirectory
%   is an ensemble label and both live in the same dataset.
%
%   A '.mat' is claimed only if it IDENTIFIES ITSELF as a curve ensemble.  A
%   .mat is a generic container and this project writes plenty of them, so
%   claiming the extension outright would make an unrelated workspace file
%   look like an input.  '.csv' is claimed on extension: nothing to inspect,
%   and a CSV in a data directory is not plausibly anything else.

    has_img = false; has_curve = false;
    folders = {img_dir};
    e = dir(img_dir);
    sd = e([e.isdir]);
    sd = sd(~ismember({sd.name}, {'.','..'}));
    for k = 1:numel(sd)
        folders{end+1} = fullfile(img_dir, sd(k).name); %#ok<AGROW>
    end

    for f = 1:numel(folders)
        ent = dir(folders{f});
        ent = ent(~[ent.isdir]);
        for k = 1:numel(ent)
            [~, ~, ext] = fileparts(ent(k).name);
            ext = lower(ext);
            if any(strcmp(ext, img_exts))
                has_img = true;
            elseif any(strcmp(ext, curve_exts))
                if is_curve_file(fullfile(folders{f}, ent(k).name), ext)
                    has_curve = true;
                end
            end
        end
    end

    if has_img && has_curve
        error('import_and_segment:mixedModality', ...
            ['this dataset mixes modalities: images and curve ensembles. ' ...
             'They are different kinds of input and cannot form one ' ...
             'coherent ensemble -- split them into separate directories.']);
    end
    if has_curve
        modality = 'curves';
    else
        modality = 'grayscale';
    end
end


function tf = is_curve_file(fpath, ext)
%IS_CURVE_FILE  Does this file actually hold curves?  See classify_modality.
    if ~strcmp(ext, '.mat')
        tf = true;                 % .csv, claimed on extension
        return
    end
    tf = false;
    try
        w = whos('-file', fpath);
        tf = any(strcmp({w.name}, 'format')) && any(strcmp({w.name}, 'offsets'));
    catch
        tf = false;                % unreadable: not our input, and not our
    end                            % place to raise about it during discovery
end


function [bnd, labels, img_info, closed] = import_curve_ensemble(img_dir, curve_exts, n_out)
%IMPORT_CURVE_ENSEMBLE  Curve-ensemble arm of import_and_segment.
%
%   Nothing is segmented -- the shapes arrive already traced.  Produces the
%   same bnd / labels / img_info the image arm does, so SRQD, PGA, MMD and the
%   plots are unchanged.
%
%   Closure is returned as the FIFTH output.  When the ensemble is mixed and
%   the caller did not ask for it (nargout < 5), this ERRORS: that caller has
%   no way to learn closure, would reach SRQD with stype='periodic', and every
%   open curve would be silently closed -- pi to 5.5598 on a unit semicircle,
%   with every downstream number then computed on a shape nobody supplied.

    bnd = {}; labels = {}; img_info = {}; closed = [];

    folders = {img_dir}; fold_labels = {};
    [~, base] = fileparts(img_dir);
    fold_labels{1} = base;
    e = dir(img_dir); sd = e([e.isdir]);
    sd = sd(~ismember({sd.name}, {'.','..'}));
    for k = 1:numel(sd)
        folders{end+1}     = fullfile(img_dir, sd(k).name);  %#ok<AGROW>
        fold_labels{end+1} = sd(k).name;                     %#ok<AGROW>
    end

    for f = 1:numel(folders)
        ent = dir(folders{f});
        ent = ent(~[ent.isdir]);
        names = sort({ent.name});
        for k = 1:numel(names)
            fpath = fullfile(folders{f}, names{k});
            [~, stem, ext] = fileparts(names{k});
            ext = lower(ext);
            if ~any(strcmp(ext, curve_exts)) || ~is_curve_file(fpath, ext)
                continue
            end

            if strcmp(ext, '.csv')
                [pts, cl] = read_curve_csv(fpath);
                these = {pts}; these_cl = cl;
                these_lab = {fold_labels{f}};
            else
                [these, these_cl, file_lab] = read_curves_mat(fpath);
                % A packed file may carry its own labels; they win over the
                % directory name, so one .mat can hold both groups of a
                % two-sample test.
                if all(strcmp(file_lab, 'curves'))
                    these_lab = repmat({fold_labels{f}}, numel(these), 1);
                else
                    these_lab = file_lab;
                end
            end

            bnd      = [bnd, these(:)'];                      %#ok<AGROW>
            closed   = [closed; these_cl(:)];                 %#ok<AGROW>
            labels   = [labels, these_lab(:)'];               %#ok<AGROW>
            img_info{end+1} = struct('img', [], 'boundaries', {these(:)'}, ...
                'dx', 0, 'dy', 0, 'label', fold_labels{f}, 'name', stem);  %#ok<AGROW>
        end
    end

    if isempty(bnd)
        error('import_and_segment:noCurves', ...
            'No curve files found in: %s', img_dir);
    end

    closed = logical(closed(:));
    if n_out < 5 && any(closed) && any(~closed)
        error('import_and_segment:mixedClosure', ...
            ['this curve ensemble is mixed: %d closed and %d open curves. ' ...
             'Closed and open curves are different objects under different ' ...
             'constraints -- their intrinsic mean is not meaningful and they ' ...
             'cannot share a coordinate chart, so they must be analysed ' ...
             'separately.\n  Request the fifth output ' ...
             '[bnd, labels, img_info, masks, closed] = import_and_segment(...) ' ...
             'and split with split_by_closure.'], ...
            sum(closed), sum(~closed));
    end
end


function val = parse_field(s, field, default)
%PARSE_FIELD  Return s.(field) if it exists, otherwise default.
    if isfield(s, field)
        val = s.(field);
    else
        val = default;
    end
end
