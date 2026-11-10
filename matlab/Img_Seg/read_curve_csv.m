function [pts, closed] = read_curve_csv(fpath)
%READ_CURVE_CSV  Read one curve from a CSV file; infer whether it is closed.
%
%   [PTS, CLOSED] = READ_CURVE_CSV(FPATH) reads a comma-separated file of
%   coordinates, one row per point, and returns the M-by-D point array and a
%   logical flag for closure.
%
%   CLOSURE IS INFERRED HERE, and that is a deliberate asymmetry with the
%   packed format (see read_curves_mat).  A CSV written by some other tool
%   carries no metadata, so geometry is the only evidence available.  A closed
%   polygon stored WITHOUT its repeated seam point therefore reads as OPEN --
%   which is correct, because it is genuinely indistinguishable from an arc.
%   When you know better, use the packed format, which records closure.
%
%   A single header row is detected and skipped.
%
%   Python twin: evie.curve_io.read_curve_csv.  Both use the same tolerance and
%   the same >= 3 point minimum, and check_curve_io_parity.m gates them.
%
%   Inputs:
%     fpath - Path to the .csv file.
%
%   Outputs:
%     pts    - M-by-D coordinates (D >= 2).
%     closed - Logical; true when norm(pts(1,:) - pts(end,:)) <= CLOSE_TOL.
%
%   See also: read_curves_mat, write_curves_mat, split_by_closure
%
%---------------------------------------------------------------------------
%   Authored: Claude Code

CLOSE_TOL = 1e-10;   % matches planar_reparam.m and evie.curve_io.CLOSE_TOL

if exist(fpath, 'file') ~= 2
    error('READ_CURVE_CSV:notFound', 'File not found: %s', fpath);
end

% dlmread is available in both MATLAB and Octave; readmatrix is MATLAB-only.
% A header row makes the numeric read fail, so retry once skipping one row
% rather than requiring the caller to know which form they have.
pts = [];
try
    pts = dlmread(fpath, ',');
catch
    try
        pts = dlmread(fpath, ',', 1, 0);
    catch err
        error('READ_CURVE_CSV:unreadable', ...
            ['%s: could not read as comma-separated numeric columns (%s). ' ...
             'Expected one row per point, columns x,y.'], fpath, err.message);
    end
end

% A header that parses as zeros is the other failure mode: dlmread turns
% non-numeric text into 0, so a header row becomes a spurious [0 0] point.
% Detect it by re-reading with a skip and preferring that if the first row
% was all zeros while no other row is.
if size(pts,1) > 1 && all(pts(1,:) == 0) && any(any(pts(2:end,:) ~= 0))
    try
        alt = dlmread(fpath, ',', 1, 0);
        if size(alt,1) == size(pts,1) - 1
            pts = alt;
        end
    catch
        % keep the original read
    end
end

if size(pts, 2) < 2
    error('READ_CURVE_CSV:tooFewColumns', ...
        '%s: expected at least 2 columns (x, y); got %d.', fpath, size(pts,2));
end
if size(pts, 1) < 3
    error('READ_CURVE_CSV:tooFewPoints', ...
        ['%s: %d point(s) is not a curve; at least 3 are needed to ' ...
         'reparameterize.'], fpath, size(pts,1));
end

closed = norm(pts(1,:) - pts(end,:)) <= CLOSE_TOL;

end
