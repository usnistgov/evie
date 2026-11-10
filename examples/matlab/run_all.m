function run_all(varargin)
%RUN_ALL  Run every MATLAB/Octave worked example, in order, in one session.
%
%   run_all              % everything
%   run_all g2image      % one track
%   run_all e03 e06      % by number
%
%   One session is deliberate: shared_setup memoises, so the suite segments
%   once instead of once per example. Run an example on its own and it pays
%   that cost itself -- the examples stay independent, the runner just avoids
%   repeating the expensive part.
%
%   ⚠ READ THE PRINTED MARKER, NOT THE EXIT STATUS.
%
%   On the Octave 10.3 Windows build this was developed against, the process
%   exits with 0xC0000005 (an ImageMagick access violation) *after all work has
%   completed*. Isolated: a bare imread of the same JPEG exits 0, and so does
%   a small PNG; it is import_and_segment on the solar frame that leaves
%   ImageMagick faulting at teardown. The computed results are correct and the
%   figures are written -- only the exit code is unreliable.
%
%   So this function prints a final line
%
%       EXAMPLES: n/m PASSED
%
%   and that line, not $?, is the thing to check.

    here = fileparts(mfilename('fullpath'));
    addpath(here);

    selectors = varargin;
    tracks = {'g2image', 'mmdg2image'};

    scripts = {};
    for t = 1:numel(tracks)
        d = fullfile(here, tracks{t});
        if exist(d, 'dir')
            listing = dir(fullfile(d, 'e*.m'));
            names = sort({listing.name});
            for k = 1:numel(names)
                scripts{end+1} = struct('track', tracks{t}, ...
                                        'name', names{k}, ...
                                        'dir', d);  %#ok<AGROW>
            end
        end
        addpath(d);
    end

    if ~isempty(selectors)
        keep = {};
        for k = 1:numel(scripts)
            hay = [scripts{k}.track '/' scripts{k}.name];
            for s = 1:numel(selectors)
                if ~isempty(strfind(lower(hay), lower(selectors{s})))
                    keep{end+1} = scripts{k};  %#ok<AGROW>
                    break
                end
            end
        end
        scripts = keep;
    end

    if isempty(scripts)
        printf('no examples matched\n');
        return
    end

    printf('running %d example(s)\n\n', numel(scripts));

    n_ok = 0;
    times = zeros(1, numel(scripts));
    status = cell(1, numel(scripts));
    for k = 1:numel(scripts)
        fn = scripts{k}.name(1:end-2);      % strip .m
        t0 = tic;
        try
            feval(fn);
            status{k} = 'ok  ';
            n_ok = n_ok + 1;
        catch err
            status{k} = 'FAIL';
            printf('\n!!! %s/%s FAILED: %s\n', scripts{k}.track, ...
                   scripts{k}.name, err.message);
        end
        times(k) = toc(t0);
    end

    printf('\n%s\nsummary\n%s\n', repmat('=',1,72), repmat('=',1,72));
    for k = 1:numel(scripts)
        printf('  %s  %6.1fs  %s/%s\n', status{k}, times(k), ...
               scripts{k}.track, scripts{k}.name);
    end
    printf('\nEXAMPLES: %d/%d PASSED   (%.1fs)\n', n_ok, numel(scripts), ...
           sum(times));
end
