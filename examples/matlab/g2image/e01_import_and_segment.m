function e01_import_and_segment()
%E01_IMPORT_AND_SEGMENT  G2Image step 1 -- image to an ensemble of curves.
%
%   Everything downstream operates on curves, never on pixels. This is the only
%   step that looks at an image, and it is where most of the judgement lives: a
%   segmentation you cannot defend makes every distance after it undefendable.
%
%   One solar image yields a few hundred closed boundaries, so a SINGLE FILE is
%   already a statistical ensemble. The sample size in this pipeline is the
%   number of shapes, not the number of images.
%
%   Twin of examples/python/g2image/01_import_and_segment.py.
%
%   ⚠ Script names cannot begin with a digit in MATLAB/Octave -- they must be
%   valid identifiers -- hence the e-prefix. The Python twins are numbered
%   plainly, so the two sets do not match character for character; the README
%   table pairs them.

    S = shared_setup('seg');

    fprintf('\n%s\ng2image/e01  Import and segment\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    info = S.img_info{1};
    fprintf('directory     : %s\n', S.sun_dir);
    fprintf('images        : %d\n', numel(S.img_info));
    fprintf('image size    : %d x %d\n', size(info.img,1), size(info.img,2));
    fprintf('boundaries    : %d\n', numel(S.bnd));

    sizes = cellfun(@(b) size(b,1), S.bnd);
    fprintf('\npoints per curve: min=%d  median=%d  max=%d\n', ...
            min(sizes), round(median(sizes)), max(sizes));
    fprintf('one curve is %d x %d -- (x, y) columns\n', size(S.bnd{1},1), ...
            size(S.bnd{1},2));

    % ---- the method is a choice --------------------------------------------
    % Six types are valid here: morph, watershed, super, mask, adapt, edge.
    % ⚠ PARITY: the Python surface has ten, and also exposes morph_radius,
    % which this surface does not -- grey_seg.m hard-codes strel('disk',50).
    % So the curve counts differ from the Python twin by construction.
    % Cropped, and measured before choosing: three full-frame segmentations of
    % this 2048^2 image cost ~220 s here and a 1024^2 crop still costs ~110 s,
    % because the radius is fixed at 50 and Octave's morphology is slow. A
    % 512^2 crop brings it to a few tens of seconds. Cropping changes the
    % counts, never the point -- which is that the METHOD changes the ensemble.
    fprintf('\ncomparing segmentation methods (on a 512^2 crop, for speed):\n');
    methods = {'morph', 'adapt', 'edge'};
    results = cell(size(methods));
    for k = 1:numel(methods)
        p = S.img_params;
        p.type = methods{k};
        p.sub_reg = [768 768; 1280 1280];
        try
            b = grey_seg(info.img, p);
            results{k} = b;
            fprintf('  %-10s -> %4d curves\n', methods{k}, numel(b));
        catch err
            results{k} = {};
            fprintf('  %-10s -> unavailable (%s)\n', methods{k}, err.message);
        end
    end

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    n = numel(methods);
    for k = 1:n
        subplot(1, n, k);
        imagesc(info.img); colormap(gray); axis image off; hold on;
        b = results{k};
        for j = 1:numel(b)
            plot(b{j}(:,1), b{j}(:,2), '-', 'Color', [0.43 0.64 0.38], ...
                 'LineWidth', 0.6);
        end
        title(sprintf('%s (%d)', methods{k}, numel(b)));
    end
    print(f, fullfile(S.out_dir, 'matlab_g2image_01_methods.png'), '-dpng');
    close(f);

    fprintf('\n--> %d curves from ONE image -- the ensemble is the shapes,\n', ...
            numel(S.bnd));
    fprintf('    not the files.\n\n');
end
