function n_fail = check_watershed_border()
%CHECK_WATERSHED_BORDER  'watershed' keeps interior shapes when keep_border is off.
%
%   N_FAIL = CHECK_WATERSHED_BORDER() checks grey_seg's 'watershed' and the
%   label_boundaries helper it now uses:
%     - label_boundaries gives scikit-image's find_boundaries(labels,
%       mode='thick') after clear_border, on two small label images (the
%       expected masks were computed in Python and are written out below);
%     - on a synthetic image of separated blobs, 'watershed' with keep_border
%       off returns shapes.  Before 2026-11-18 it cleared the boundary
%       network as one connected set touching the frame and returned none;
%     - keep_border on returns at least as many;
%     - 'super', removed 2026-11-18, is refused with grey_seg:unknownType.
%   Runs under MATLAB and Octave.  Returns the number of failures (0 = all
%   pass).  The owner's launch decision PAR-1.
%
%   See also: grey_seg, label_boundaries
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: Img_Seg/ -> matlab/ on path, then setup() (EBC script pattern)
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup();
n_fail = 0;

% ---- label_boundaries against Python (find_boundaries 'thick') -----------
A = [1 1 2 2; 1 1 2 2; 3 3 4 4; 3 3 4 4];
A_keep = logical([0 1 1 0; 1 1 1 1; 1 1 1 1; 0 1 1 0]);
n_fail = n_fail + check('A, keep_border: both sides of every boundary', ...
    isequal(label_boundaries(A, true), A_keep));
n_fail = n_fail + check('A, cleared: every label touches the frame, nothing left', ...
    ~any(any(label_boundaries(A, false))));
B = ones(6);  B(3:4, 3:4) = 2;
B_ring = logical([0 0 0 0 0 0; 0 0 1 1 0 0; 0 1 1 1 1 0; ...
                  0 1 1 1 1 0; 0 0 1 1 0 0; 0 0 0 0 0 0]);
n_fail = n_fail + check('B, keep_border: the ring around the inner label', ...
    isequal(label_boundaries(B, true), B_ring));
n_fail = n_fail + check('B, cleared: the inner label survives, same ring', ...
    isequal(label_boundaries(B, false), B_ring));

% ---- grey_seg 'watershed' on separated blobs -----------------------------
[x, y] = meshgrid(1:160, 1:160);
img = zeros(160);
for cx = 25:35:140
    for cy = 25:35:140
        img = img + exp(-((x - cx).^2 + (y - cy).^2) / (2 * 6^2));
    end
end
img = uint8(255 * img / max(img(:)));
p = struct('type', 'watershed', 'scale', 0, 'min_arc', 5, 'tol_int', 1e-8);
bnd = grey_seg(img, p);
n_fail = n_fail + check(sprintf('watershed, keep_border off: shapes come back (%d)', ...
    numel(bnd)), numel(bnd) > 0);
p.keep_border = true;
bndk = grey_seg(img, p);
n_fail = n_fail + check(sprintf('watershed, keep_border on: at least as many (%d)', ...
    numel(bndk)), numel(bndk) >= numel(bnd));

% ---- 'super' is gone ------------------------------------------------------
try
    grey_seg(img, struct('type', 'super', 'scale', 0, 'min_arc', 5, 'tol_int', 1e-8));
    refused = false;
catch err
    refused = strcmp(err.identifier, 'grey_seg:unknownType');
end
n_fail = n_fail + check('''super'' is refused as an unknown type', refused);

if n_fail == 0
    fprintf('\nPASS - watershed keeps interior shapes; label_boundaries matches Python\n');
else
    fprintf('\n%d FAILURES\n', n_fail);
end

end

function bad = check(name, ok)
%CHECK  Print PASS or FAIL for one named condition.
    if ok
        fprintf('%s: PASS\n', name);  bad = 0;
    else
        fprintf('%s: FAIL\n', name);  bad = 1;
    end
end
