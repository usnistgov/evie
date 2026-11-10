function params = mmd_params(varargin)
%MMD_PARAMS  MMD settings used by the worked examples.
%
%   sig = -1 selects the median heuristic for the kernel bandwidth.
%   shuff is deliberately modest so the examples rerun quickly; a real
%   analysis wants far more permutations, because the smallest p-value a
%   permutation test can report is 1/(shuff+1).
%
%   ⚠ alpha is the TOTAL budget. gMMD applies the alpha/2 Bonferroni split to
%   the marginals ITSELF -- pass a pre-halved alpha and they run at alpha/4.

    params = struct();
    params.sig       = -1;
    params.shuff     = 200;
    params.bootForce = 1;
    params.alpha     = 0.05;
    params.version   = 'custom';
    params.stnd      = false;
    params.test      = 'both';

    % ⚠ REQUIRED UNDER OCTAVE. The kernel path defaults to MATLAB's
    % 'fastsquaredeuclidean', which Octave's pdist2 does not implement -- and
    % it does not fail with "unknown metric", it fails with
    %   pdist2: missing value in optional name/value paired arguments
    % from three layers down, which is not a hint. mmdG2Image.m sets the same
    % override. 'squaredeuclidean' is also the EXACT form: the fast expansion
    % is lossy exactly for near-coincident points.
    if exist('OCTAVE_VERSION', 'builtin') ~= 0
        params.nml_dist = 'squaredeuclidean';
    end

    for k = 1:2:numel(varargin)
        params.(varargin{k}) = varargin{k+1};
    end
end
