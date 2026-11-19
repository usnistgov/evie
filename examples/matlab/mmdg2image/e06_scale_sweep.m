function e06_scale_sweep()
%E06_SCALE_SWEEP  mmdG2Image step 6 -- sweeping the smoothing scale, cheaply.
%
%   .scale controls how much a boundary is smoothed before curves are traced.
%   It is a genuine analysis choice, and a verdict that survives only at one
%   scale is not much of a verdict -- so mmdG2Image sweeps it.
%
%   The naive sweep costs a full re-segmentation per scale. The pipeline
%   avoids that because of WHERE .scale actually enters: the FINAL
%   mask -> boundary extraction (maskLevelSet, or bwboundaries at scale 0).
%   Everything upstream -- read, crop, threshold, morphology -- is
%   scale-INDEPENDENT. So segment once, keep the binary mask, and replay only
%   the cheap tail.
%
%   BOUNDARIES_FROM_MASKS is BIT-IDENTICAL to re-segmenting, not an
%   approximation. This example checks that claim point by point rather than
%   asserting it, which is also what CHECK_SWEEP_MASK_PARITY.M gates.
%
%   ⚠ TWO DIFFERENCES FROM PYTHON, both deliberate:
%
%   * The Python twin calls grey_seg directly with mask_out=[]. That is not
%     available here, because import_and_segment's preprocess() -- the
%     grayscale conversion this JPEG needs -- is a SUBFUNCTION and cannot be
%     called from outside. Passing raw imread output to grey_seg looks like it
%     works and quietly analyses the wrong thing. So this example takes the
%     MATLAB route: import_and_segment's optional FOURTH output, which is the
%     same cache in whole-directory form.
%   * grey_seg.m hard-codes strel('disk',50) where Python exposes
%     morph_radius, so the curve counts here differ from the Python twin's by
%     construction. The claim being checked is identical either way.
%
%   Twin of examples/python/mmdg2image/06_scale_sweep.py.

    S = shared_setup();

    fprintf('\n%s\nmmdg2image/e06  Scale sweep via mask replay\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    % A full 2048^2 frame, because the point of this step is a cost that
    % actually hurts. On a small image segmentation finishes in a blink and
    % the saving would be invisible.
    %
    % Cropped to a sub-region because this example runs as part of a suite.
    % Cropping changes the numbers, never the claim -- the replay is
    % bit-identical at any crop. NOTE the layout grey_seg actually indexes:
    % rows come from column 2 of sub_reg and columns from column 1. Square
    % here, so it does not bite, but do not assume otherwise elsewhere.
    p = S.img_params;
    p.sub_reg = [512 512; 1536 1536];

    scales = [0 2 5 8];

    % ---- the expensive way --------------------------------------------------
    fprintf('\nfull re-segmentation at each scale:\n');
    slow  = cell(1, numel(scales));
    t_full = 0;
    for k = 1:numel(scales)
        p.scale = scales(k);
        t0 = tic;
        bnd = import_and_segment(S.sun_dir, p);
        dt = toc(t0);
        t_full = t_full + dt;
        slow{k} = bnd;
        fprintf('  scale %4.1f  ->  %4d curves   %5.2fs\n', ...
                scales(k), numel(bnd), dt);
    end

    % ---- the cheap way ------------------------------------------------------
    fprintf('\nreplay from one cached mask:\n');
    p.scale = scales(1);
    t0 = tic;
    [~, ~, info, masks] = import_and_segment(S.sun_dir, p);
    t_seg = toc(t0);
    fprintf('  segment once (%d mask(s) cached)    %5.2fs\n', ...
            numel(masks), t_seg);

    fast = cell(1, numel(scales));
    t_replay = 0;
    for k = 1:numel(scales)
        t0 = tic;
        bnd = boundaries_from_masks(masks, p, scales(k));
        dt = toc(t0);
        t_replay = t_replay + dt;
        fast{k} = bnd;
        fprintf('  scale %4.1f  ->  %4d curves   %5.2fs\n', ...
                scales(k), numel(bnd), dt);
    end

    % ---- the claim, checked -------------------------------------------------
    fprintf('\nis the replay bit-identical to re-segmenting?\n');
    all_ok = true;
    for k = 1:numel(scales)
        a = slow{k}; b = fast{k};
        same = numel(a) == numel(b);
        if same
            for j = 1:numel(a)
                if ~isequal(a{j}, b{j}); same = false; break; end
            end
        end
        all_ok = all_ok && same;
        if same, verdict = 'true'; else, verdict = 'FALSE'; end
        fprintf('  scale %4.1f  counts %4d vs %4d   points identical: %s\n', ...
                scales(k), numel(a), numel(b), verdict);
    end

    fprintf('\n  all scales bit-identical: %d\n', all_ok);
    fprintf('  full re-segmentation %5.2fs   replay %5.2fs   (%.1fx)\n', ...
            t_full, t_seg + t_replay, t_full / max(t_seg + t_replay, 1e-9));
    fprintf(['\n  The saving grows with the number of scales, because the\n' ...
             '  one-off segmentation is amortized over the whole sweep. It is\n' ...
             '  also BOUNDED, and worth knowing by how much: the extraction\n' ...
             '  tail is paid at every scale either way, so the ceiling is set\n' ...
             '  by how much of grey_seg sits UPSTREAM of it. The Python twin\n' ...
             '  measures about the same factor on the same crop, which is the\n' ...
             '  agreement to look for -- not identical seconds.\n']);

    if ~all_ok
        error('e06_scale_sweep:notIdentical', ...
              'mask replay diverged from re-segmentation -- this is a defect');
    end

    % ---- figure -------------------------------------------------------------
    % Draw the CROPPED image. grey_seg applies sub_reg BEFORE tracing, so the
    % boundaries come back in crop coordinates; over the full 2048^2 frame they
    % would pile into one quadrant -- a figure that looks plausible and is
    % wrong. img_info holds the preprocessed image before cropping, so crop it
    % here with the same indices grey_seg uses.
    img = info{1}.img;
    img = img(p.sub_reg(1,2):p.sub_reg(2,2), p.sub_reg(1,1):p.sub_reg(2,1));

    % ⚠ COLUMN ORDER, which is easy to get backwards and hard to see. The
    % tracers emit (row, col) -- verified on an asymmetric synthetic mask (rows
    % 20-40, cols 100-180): bwboundaries and maskLevelSet(BW', s) BOTH give
    % c1 = [20 40]. critEnsemble then SWAPS the columns on its way out
    % (critEnsemble.m line 50), so anything that has been through the criteria
    % filter -- which is everything here, chk_crit is true -- is (x, y).
    % So the overlay is plot(c(:,1), c(:,2)). Transposing it mirrors every
    % curve about the diagonal, and on a near-round object like the solar disk
    % that looks entirely plausible.
    f = example_figure();
    for k = 1:numel(scales)
        subplot(1, numel(scales), k);
        imagesc(img); colormap(gray); axis image off; hold on;
        for j = 1:numel(fast{k})
            c = fast{k}{j};
            plot(c(:,1), c(:,2), 'Color', [0.431 0.635 0.384], 'LineWidth', 0.8);
        end
        title(sprintf('scale %.1f  (%d)', scales(k), numel(fast{k})));
    end
    print(f, fullfile(S.out_dir, 'matlab_mmd_06_scale_sweep.png'), '-dpng');
    close(f);

    fprintf(['\n--> scale enters at the LAST step, so a sweep can replay the\n' ...
             '    tail instead of re-segmenting -- and the result is identical,\n' ...
             '    not merely close.\n\n']);
end
