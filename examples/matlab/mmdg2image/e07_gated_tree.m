function e07_gated_tree()
%E07_GATED_TREE  mmdG2Image step 7 -- not just WHETHER, but WHICH factor.
%
%   SRQD separated undulation from scaling, so a two-sample test can do better
%   than "these differ". The gated tree asks three questions in a fixed order:
%
%     1. a JOINT gate on the product kernel, at the FULL alpha
%     2. only if it fires, the two MARGINALS at alpha/2 each (Bonferroni)
%     3. the coupling channel H_C is DEDUCED BY ELIMINATION, never tested
%
%   That third point is the contribution. If the joint law differs but neither
%   marginal does, the difference has to live in how the two factors are
%   COUPLED -- and you get that conclusion without ever computing a copula.
%
%   ⚠ Three things that are easy to get wrong:
%
%   * alpha is the TOTAL budget. gMMD applies the alpha/2 split ITSELF. Pass a
%     pre-halved alpha and the marginals silently run at alpha/4.
%   * The FTE leaf is a DISJUNCTION, not a coupling verdict: "failed to
%     explain" means EITHER genuine coupling OR a marginal difference too small
%     for the marginal tests to see. Reporting it as "the coupling differs"
%     overclaims.
%   * A single-seed FTE demonstration has roughly a 5% chance of not
%     reproducing, because pure coupling has identical marginals BY
%     CONSTRUCTION, so both marginal tests face a TRUE null and each
%     false-positives at about alpha/2.
%
%   ⚠ p-values are never compared between the languages -- MATLAB and Python seed
%   independently. What matches is every deterministic quantity and the
%   categorical leaf, which is what check_gmmd_parity.m gates.
%
%   Twin of examples/python/mmdg2image/07_gated_tree.py.

    S = shared_setup();
    alpha = 0.05;
    n = 120;

    fprintf('\n%s\nmmdg2image/e07  The gated decision tree\n%s\n', ...
            repmat('=',1,72), repmat('=',1,72));
    fprintf('alpha = %g TOTAL; gMMD splits it to alpha/2 = %g for the\n', ...
            alpha, alpha/2);
    fprintf('marginals itself. Do not pre-halve it.\n\n');
    fprintf('  %-22s%-18s%4s%9s\n', 'case', 'leaf', 'H', 'passes');
    fprintf('  %s\n', repmat('-', 1, 60));

    cases = {'identical', 'undulation shifted', 'scaling shifted', ...
             'both shifted', 'pure coupling'};
    leaves = cell(size(cases));
    for k = 1:numel(cases)
        [T1, S1, T2, S2] = synthetic_case(cases{k}, n);
        p = mmd_params('alpha', alpha, 'shuff', 200);
        out = gMMD(T1, S1, T2, S2, p);
        leaves{k} = out.leaf;
        fprintf('  %-22s%-18s%4d%9d\n', cases{k}, out.leaf, out.H, out.passes);
    end

    fprintf(['\n  `passes` is the number of calibration passes actually spent.\n' ...
             '  The gate alone costs 1; reaching the marginals costs 3. A tree\n' ...
             '  that stops early is cheaper, which is the point of gating.\n']);

    if any(strcmp(leaves, 'FTE'))
        fprintf(['\n  The pure-coupling case reached the FTE leaf: the joint gate\n' ...
                 '  fired and neither marginal did, so H_C = 0 was DEDUCED, not\n' ...
                 '  tested. See the header for why that is a disjunction and why\n' ...
                 '  a single seed is not a demonstration.\n']);
    else
        fprintf(['\n  No case reached FTE on this draw. That is not a failure --\n' ...
                 '  see the seed-sensitivity note in the header.\n']);
    end

    % ---- figure -------------------------------------------------------------
    f = example_figure(); hold on;
    uniq = unique(leaves);
    cols = [0.22 0.53 0.90; 0.10 0.62 0.44; 0.84 0.32 0.51; 0.79 0.52 0.00];
    for k = 1:numel(cases)
        ci = find(strcmp(uniq, leaves{k}), 1);
        bar(k, 1, 'FaceColor', cols(mod(ci-1, size(cols,1))+1, :));
        text(k, 0.5, leaves{k}, 'Rotation', 90, 'HorizontalAlignment', 'center');
    end
    set(gca, 'XTick', 1:numel(cases), 'XTickLabel', cases);
    set(gca, 'YTick', []);
    title({'Each constructed case reaches its own leaf', ...
           '(colors are CATEGORICAL -- a name, not a size)'});
    print(f, fullfile(S.out_dir, 'matlab_mmd_07_gated_tree.png'), '-dpng');
    close(f);

    fprintf('\n--> The tree says WHICH factor differs, and deduces the third\n');
    fprintf('    channel rather than testing it.\n\n');
end


function [T1, S1, T2, S2] = synthetic_case(kind, n)
%SYNTHETIC_CASE  Two 3-D factor pairs with a KNOWN relationship.
%   Constructed rather than measured, because the point is to show the tree
%   reaching each leaf -- which needs cases whose right answer is known.
    rand('seed', 0); randn('seed', 0);          %#ok<RAND>  Octave-compatible
    T1 = randn(3, n); S1 = randn(3, n);
    T2 = randn(3, n); S2 = randn(3, n);
    switch kind
        case 'identical'
            % nothing to do
        case 'undulation shifted'
            T2 = T2 + 0.9;
        case 'scaling shifted'
            S2 = S2 + 0.9;
        case 'both shifted'
            T2 = T2 + 0.9; S2 = S2 + 0.9;
        case 'pure coupling'
            % Identical marginals BY CONSTRUCTION; only the T-S correlation
            % flips sign between the two ensembles.
            z = randn(3, n); T1 = z; S1 = z*0.8 + randn(3, n)*0.6;
            w = randn(3, n); T2 = w; S2 = -w*0.8 + randn(3, n)*0.6;
    end
end
