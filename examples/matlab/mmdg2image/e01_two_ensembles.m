function e01_two_ensembles()
%E01_TWO_ENSEMBLES  mmdG2Image step 1 -- two ensembles, and why exactly two.
%
%   A two-sample test compares two populations, so the dataset has to say which
%   shapes belong to which. The convention is that SUBDIRECTORY NAMES ARE
%   ENSEMBLE LABELS, and it is deliberately rigid:
%
%   * EXACTLY TWO groups are inferred. Three or more raises rather than
%     silently taking the first two -- the older behavior quietly discarded
%     the rest and answered a question nobody asked.
%   * Loose files at the top level become a group called 'root' when
%     subdirectories also exist. That combination once became the second
%     ensemble of a two-sample test on its own.
%
%   Both failure modes produced a confident answer to the wrong question, which
%   is worse than an error.
%
%   data/sun_temporal is the shipped two-group set: the same SDO/AIA 193
%   channel on two dates, one subdirectory each. Same instrument, same
%   channel, different day -- so the contrast is physical and its answer is
%   genuinely open, which is the honest shape of the question this pipeline
%   exists to ask.
%
%   Twin of examples/python/mmdg2image/01_two_ensembles.py.

    S = shared_setup();

    fprintf('\n%s\nmmdg2image/e01  Splitting a directory into two ensembles\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    % Shares the session cache with every other mmdg2image example, so the
    % frames are segmented once per run rather than once per script.
    [X1, X2, names, img_info] = temporal_ensembles(S);
    labels = [repmat(names(1), 1, numel(X1)), repmat(names(2), 1, numel(X2))];
    bnd = [X1, X2];
    n_files = numel(dir(fullfile(S.sun_temporal_dir, '*', '*.jpg')));
    fprintf('\n  files on disk : %d\n', n_files);
    fprintf('  images kept   : %d\n', numel(img_info));
    fprintf('  boundaries    : %d\n', numel(bnd));
    for k = 1:numel(names)
        fprintf('    %-10s %4d shapes\n', names{k}, sum(strcmp(labels, names{k})));
    end

    if numel(img_info) < n_files
        fprintf('\n  WARNING: %d file(s) produced NO contours and were dropped.\n', ...
                n_files - numel(img_info));
    end
    fprintf(['\n  NOTE: the Python twin reports MORE curves on this same data\n' ...
             '    (117 and 66 against %d and %d here). That is the documented\n' ...
             '    parity divergence, not a disagreement about the data:\n' ...
             '    grey_seg.m hard-codes strel(''disk'',50) where Python exposes\n' ...
             '    morph_radius and the examples set it to 20. Same pipeline,\n' ...
             '    one knob that only one surface offers.\n'], ...
            numel(X1), numel(X2));

    fprintf('\n  X1 = %-10s %d curves\n', names{1}, numel(X1));
    fprintf('  X2 = %-10s %d curves\n', names{2}, numel(X2));
    fprintf(['\n  Order is preserved within each ensemble, which is what lets a\n' ...
             '  witness value later be traced back to the shape that made it.\n']);
    fprintf('\n  The ensembles are UNEQUAL in size, which MMD handles -- it\n');
    fprintf('  compares distributions, not paired samples.\n');

    % ---- figure -------------------------------------------------------------
    f = example_figure();
    for row = 1:2
        if row == 1, X = X1; else, X = X2; end
        idx = round(linspace(1, numel(X), 6));
        for col = 1:6
            subplot(2, 6, (row-1)*6 + col);
            c = X{idx(col)};
            plot(c(:,1), c(:,2), 'LineWidth', 1.1);
            axis equal off;
            if col == 1, title(names{row}); end
        end
    end
    print(f, fullfile(S.out_dir, 'matlab_mmd_01_two_ensembles.png'), '-dpng');
    close(f);

    fprintf('\n--> Subdirectories are the labels. Exactly two, or say which two.\n\n');
end
