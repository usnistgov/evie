function e05_decision_landscape()
%E05_DECISION_LANDSCAPE  mmdG2Image step 5 -- the landscape and its ambiguity.
%
%   A grid of verdicts raises an obvious question: what if the cells disagree?
%   The decision landscape answers it quantitatively. For each retained rank r
%   it pools the outcomes across n_re into
%
%       P(accept),  P(reject),  and  ambiguity = 4 * P(accept) * P(reject)
%
%   That ambiguity is a parabola peaking at 1 when the grid splits exactly
%   50/50 and falling to 0 when every cell agrees, either way. It does NOT
%   measure how different the ensembles are -- it measures how much the answer
%   depended on the analysis choices, which is a different and often more
%   important thing to report.
%
%   ⚠ AMBIGUITY IS COMPUTED ACROSS n_re AT FIXED r, so it is BLIND to
%   disagreement BETWEEN rows by construction. A row can read 0.000 while the
%   verdict flips from one r to the next. Read the whole landscape; a single
%   ambiguity number is not a summary of the grid.
%
%   A landscape needs a real grid: at least 2 values of r AND 2 of n_re.
%
%   Twin of examples/python/mmdg2image/05_decision_landscape.py.

    S = shared_setup();
    [X1, X2, names] = temporal_ensembles(S);
    params = mmd_params('shuff', 150);

    r_vals   = [2 4 8 16];
    nre_vals = [80 120 200];
    channels = {'Grassmannian', 'SPD'};

    fprintf('\n%s\nmmdg2image/e05  Decision landscapes and ambiguity\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('  %s: %d   %s: %d\n', names{1}, numel(X1), names{2}, numel(X2));
    fprintf('  grid %d x %d = %d cells per channel\n', numel(r_vals), ...
            numel(nre_vals), numel(r_vals)*numel(nre_vals));

    [MMD, rslt] = shapemmd(r_vals, nre_vals, X1, X2, params, S.stype);
    [ambig, pr_reject, pr_accept] = decision_land(r_vals, nre_vals, MMD, rslt);

    for c = 1:numel(channels)
        fprintf('\n%s\n', channels{c});
        fprintf('  %5s%12s%12s%12s   verdicts across n_re\n', ...
                'r', 'P(accept)', 'P(reject)', 'ambiguity');
        for i = 1:numel(r_vals)
            marks = '';
            for j = 1:numel(nre_vals)
                if isnan(rslt(i,j,c)); marks(end+1) = '?';
                elseif rslt(i,j,c) == 1; marks(end+1) = 'o';
                else; marks(end+1) = 'X'; end
            end
            fprintf('  %5d%12.3f%12.3f%12.3f   %s\n', r_vals(i), ...
                    pr_accept(i,c), pr_reject(i,c), ambig(i,c), marks);
        end

        if max(ambig(:,c)) > 0
            [~, pk] = max(ambig(:,c));
            fprintf('  most ambiguous at r = %d (%.3f)\n', r_vals(pk), ambig(pk,c));
        else
            fprintf('  ambiguity is 0 at every r: each row of n_re agrees\n');
        end

        % Whether the ROWS agree with each other is a separate question that
        % this statistic cannot see.
        %
        % ⚠ nanmean is not available in a bare Octave install (it lives in the
        % statistics package and is not guaranteed), so the NaN-aware row mean
        % is written out rather than assumed.
        rowmean = nan(numel(r_vals), 1);
        for i = 1:numel(r_vals)
            row = rslt(i,:,c);
            row = row(~isnan(row));
            if ~isempty(row), rowmean(i) = mean(row); end
        end
        valid = ~isnan(rowmean);
        if numel(unique(rowmean(valid))) > 1
            flip = find(valid & rowmean ~= rowmean(find(valid,1)), 1);
            fprintf('  WARNING: the ROWS disagree; the verdict changes at r = %d.\n', ...
                    r_vals(flip));
            fprintf('    Ambiguity reads 0.000 throughout anyway, because each\n');
            fprintf('    row really IS internally unanimous. That is the blind\n');
            fprintf('    spot, not a bug.\n');
        end
    end

    fprintf(['\n  Ambiguity says how much the verdict depended on the LANDMARK\n' ...
             '  COUNT. It is blind to disagreement between ranks. Too few\n' ...
             '  retained modes is also not a neutral choice: at small r the\n' ...
             '  model cannot represent enough variation to see a difference\n' ...
             '  that is really there.\n']);

    % ---- figure -------------------------------------------------------------
    try
        plot_decision(r_vals, nre_vals, MMD, rslt, [], params, gray(256));
        fh = get(0, 'CurrentFigure');
        if ~isempty(fh)
            print(fh, fullfile(S.out_dir, 'matlab_mmd_05_decision.png'), '-dpng');
        end
        close all;
    catch err
        fprintf('\n  plot_decision unavailable here: %s\n', err.message);
        f = example_figure();
        plot(r_vals, ambig(:,1), 'o-'); grid on;
        xlabel('r'); ylabel('ambiguity');
        title('Ambiguity vs retained rank (Grassmannian)');
        print(f, fullfile(S.out_dir, 'matlab_mmd_05_decision.png'), '-dpng');
        close(f);
    end

    fprintf('\n--> A landscape reports how much the verdict depended on\n');
    fprintf('    choices you made.\n\n');
end
