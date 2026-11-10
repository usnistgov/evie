function e04_witness()
%E04_WITNESS  mmdG2Image step 4 -- WHICH shapes drive the verdict.
%
%   A p-value says the two ensembles differ. It does not say HOW, and it
%   certainly does not point at a shape. The witness function does: it is the
%   RKHS function that maximally separates the two mean embeddings, evaluated
%   at each sample. Its magnitude says how strongly a shape contributes.
%
%   This is the step that turns a hypothesis test into something a domain
%   expert can argue with. "The distributions differ, p = 0.005" invites trust.
%   "These shapes are what makes them differ, here they are" invites a
%   scientist to look and say whether the difference is real or an artefact of
%   segmentation.
%
%   ⚠ What separates the ensembles is the SHIFT BETWEEN the two witness
%   distributions, not the sign of either one. Reading "positive means ensemble
%   1" off an absolute sign can report a failure that is not there.
%
%   This surface has plot_witness.m, a single call producing the 2x2 panel plus
%   a histogram. Python splits the same content across plot_witness_shapes and
%   plot_witness_hist.
%
%   Twin of examples/python/mmdg2image/04_witness.py.

    S = shared_setup();
    [X1, X2, names] = temporal_ensembles(S);
    params = mmd_params();
    r = 8;

    fprintf('\n%s\nmmdg2image/e04  Witness functions\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));

    [MMD, rslt, ~, SST1, SST2, X0, U_r, ~, ~, wit1, wit2] = ...
        shapemmd(r, S.n_re, X1, X2, params, S.stype);

    fprintf('\n  %s: %d shapes   %s: %d shapes\n', names{1}, numel(X1), ...
            names{2}, numel(X2));
    fprintf('  witness arrays: wit1 %s, wit2 %s  (one column per channel)\n\n', ...
            mat2str(size(wit1)), mat2str(size(wit2)));

    chans = {'Grassmannian', 'SPD'};
    for c = 1:min(numel(chans), size(wit1,2))
        w1 = wit1(:,c); w2 = wit2(:,c);
        if rslt(1,1,c) == 0, dec = 'reject'; else, dec = 'fail to reject'; end
        fprintf('%s channel -- MMD = %.4f (%s)\n', chans{c}, MMD(1,1,c), dec);
        fprintf('  %-10s witness  mean %+.4f   range [%+.4f, %+.4f]\n', ...
                names{1}, mean(w1), min(w1), max(w1));
        fprintf('  %-10s witness  mean %+.4f   range [%+.4f, %+.4f]\n', ...
                names{2}, mean(w2), min(w2), max(w2));

        shift  = mean(w1) - mean(w2);
        pooled = std([w1; w2]);
        fprintf('  shift between the two means: %+.4f  (%+.2f pooled SDs)\n', ...
                shift, shift / max(pooled, 1e-12));
        cut = 0.5 * (mean(w1) + mean(w2));
        acc = 0.5 * (mean(w1 > cut) + mean(w2 <= cut));
        fprintf('  splitting at the midpoint classifies %.0f%% correctly ', acc*100);
        fprintf('(50%% = chance)\n');

        [~, ord1] = sort(abs(w1), 'descend');
        [~, ord2] = sort(abs(w2), 'descend');
        k = min(3, numel(w1));
        fprintf('  most influential %s: %s\n', names{1}, mat2str(ord1(1:k)'));
        fprintf('  most influential %s: %s\n\n', names{2}, ...
                mat2str(ord2(1:min(3,numel(w2)))'));
    end

    fprintf(['  Those indices are into the ORIGINAL per-ensemble order, so they\n' ...
             '  name specific curves you can go and look at. That is the whole\n' ...
             '  point: a witness turns a p-value into a list of exhibits.\n']);

    % ---- figure -------------------------------------------------------------
    SST1 = sst_approx(SST1, X0, U_r);
    SST2 = sst_approx(SST2, X0, U_r);
    try
        plot_witness(SST1, SST2, wit1, wit2, params.test, gray(256), names, ...
                     'IsOctave', S.is_octave);
        fh = get(0, 'CurrentFigure');
        if ~isempty(fh)
            print(fh, fullfile(S.out_dir, 'matlab_mmd_04_witness.png'), '-dpng');
        end
        close all;
    catch err
        fprintf('\n  plot_witness unavailable here: %s\n', err.message);
    end

    fprintf('\n--> A p-value says THAT they differ; the witness says WHICH\n');
    fprintf('    shapes, and lets an expert disagree.\n\n');
end
