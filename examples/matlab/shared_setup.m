function S = shared_setup(what)
%SHARED_SETUP  Common state for the worked examples (MATLAB / Octave twin).
%
%   S = SHARED_SETUP()          parameters and paths only
%   S = SHARED_SETUP('seg')     ... plus segmented boundaries
%   S = SHARED_SETUP('srqd')    ... plus the SRQD/SST structure
%   S = SHARED_SETUP('pga')     ... plus the Grassmannian and SPD PGA
%
%   Mirrors examples/python/_shared.py. Every example is independently
%   runnable in any order: each rebuilds what it needs rather than reading a
%   file some earlier script left behind. A cache on disk can go stale against
%   the code, and then an example prints numbers that no longer match what the
%   library does -- documentation that is wrong while looking right.
%
%   Results are memoised in a global for the length of one Octave/MATLAB
%   session, so run_all segments once instead of once per example. Run an
%   example on its own and it pays the full cost itself.
%
%   PARITY NOTE. The Python examples set morph_radius = 20 to keep
%   segmentation to about 6 s. That parameter does not exist in MATLAB:
%   grey_seg.m hard-codes strel('disk',50). So these examples use the MATLAB
%   default, take longer, and produce a different number of curves than their
%   Python twins. The pipeline is the same; the segmentation knob is not
%   exposed here. Do not "fix" the Python examples to match by hard-coding.

    if nargin < 1, what = 'params'; end

    global EVIE_EXAMPLE_CACHE
    if isempty(EVIE_EXAMPLE_CACHE)
        EVIE_EXAMPLE_CACHE = struct();
    end

    % ---- paths and parameters -------------------------------------------
    if ~isfield(EVIE_EXAMPLE_CACHE, 'base')
        here = fileparts(mfilename('fullpath'));
        repo = fileparts(fileparts(here));           % examples/matlab -> repo
        addpath(fullfile(repo, 'matlab'));
        [DATA_PATH, is_octave] = setup();

        B = struct();
        B.repo       = repo;
        B.DATA_PATH  = DATA_PATH;
        B.is_octave  = is_octave;
        B.sun_dir          = fullfile(DATA_PATH, 'sun');
        B.sun_temporal_dir = fullfile(DATA_PATH, 'sun_temporal');
        B.out_dir    = fullfile(repo, 'examples', '_output');
        B.n_re       = 200;
        B.r          = 20;
        B.stype      = 'periodic';

        B.img_params = struct('type','morph', 'scale',5, 'min_arc',50, ...
                              'tol_int',1e-8, 'chk_crit',true);

        if ~exist(B.out_dir, 'dir'), mkdir(B.out_dir); end

        % Headless figures. See example_figure() below for why the toolkit has
        % to be named on the figure itself and not only as a default.
        if is_octave
            available = available_graphics_toolkits();
            if any(strcmp(available, 'gnuplot'))
                graphics_toolkit('gnuplot');
            end
        end

        EVIE_EXAMPLE_CACHE.base = B;
    end
    S = EVIE_EXAMPLE_CACHE.base;

    % ---- stage 1: segmentation ------------------------------------------
    if any(strcmp(what, {'seg','srqd','pga'}))
        if ~isfield(EVIE_EXAMPLE_CACHE, 'seg')
            [bnd, labels, img_info] = import_and_segment(S.sun_dir, S.img_params);
            EVIE_EXAMPLE_CACHE.seg = struct('bnd',{bnd}, 'labels',{labels}, ...
                                            'img_info',{img_info});
        end
        S.bnd      = EVIE_EXAMPLE_CACHE.seg.bnd;
        S.labels   = EVIE_EXAMPLE_CACHE.seg.labels;
        S.img_info = EVIE_EXAMPLE_CACHE.seg.img_info;
    end

    % ---- stage 2: SRQD ---------------------------------------------------
    if any(strcmp(what, {'srqd','pga'}))
        if ~isfield(EVIE_EXAMPLE_CACHE, 'srqd')
            [SST, L, R] = SRQD(S.bnd, S.n_re, S.stype);
            EVIE_EXAMPLE_CACHE.srqd = struct('SST',SST, 'L',L, 'R',R);
        end
        S.SST = EVIE_EXAMPLE_CACHE.srqd.SST;
        S.L   = EVIE_EXAMPLE_CACHE.srqd.L;
        S.R   = EVIE_EXAMPLE_CACHE.srqd.R;
    end

    % ---- stages 3-4: PGA on both factors ---------------------------------
    if strcmp(what, 'pga')
        if ~isfield(EVIE_EXAMPLE_CACHE, 'pga')
            N   = size(S.SST.Xstnd, 3);
            r   = min(S.r, N - 1);
            X0  = Gr_intrinsicmean(S.SST.Xstnd);
            [U_r, Sigma, T] = Gr_PGA(X0, S.SST.Xstnd, r);
            P0  = SPD_intrinsicmean(S.SST.P);
            [L_r, ~, Sc] = SPD_PGA(P0, S.SST.P, 3);
            EVIE_EXAMPLE_CACHE.pga = struct('X0',X0, 'U_r',U_r, ...
                'Sigma',Sigma, 'gr_coords',T, 'P0',P0, 'L_r',L_r, ...
                'spd_coords',Sc, 'r_eff',r);
        end
        P = EVIE_EXAMPLE_CACHE.pga;
        S.X0 = P.X0; S.U_r = P.U_r; S.Sigma = P.Sigma;
        S.gr_coords = P.gr_coords;
        S.P0 = P.P0; S.L_r = P.L_r; S.spd_coords = P.spd_coords;
        S.r_eff = P.r_eff;
    end
end
