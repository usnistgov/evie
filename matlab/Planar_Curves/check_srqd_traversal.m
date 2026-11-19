function n_fail = check_srqd_traversal()
%CHECK_SRQD_TRAVERSAL  Gate for SRQD's 'Traversal' option and chiral_reference.
%
%   N_FAIL = CHECK_SRQD_TRAVERSAL() returns the number of failed comparisons
%   (0 = all pass).  Octave-compatible; run after any change to SRQD.m,
%   cycl_procrustes.m or chiral_reference.m.
%
%   Part A  chiral_reference against Python, and the symmetries it lacks.
%   Part B  closed curves: a curve, its reversal and its mirror image register
%           to one point under 'either'; under 'given' the reversal lands
%           elsewhere; the traversal kept per curve, its margin and the
%           pairwise distances agree with Python.
%   Part C  open curves: the same invariances, 'given' unaligned as before,
%           and the first curve as the default reference.
%   Part D  the warning for a mirror-symmetric reference.
%   Part E  refusals.
%   Part F  sst_tPCA forwards params.ref_shape, as an array or a function
%           of n_re.
%
%   Expected values generated 2026-10-26 by
%     python/scripts/gen_srqd_traversal_parity_fixture.py
%   which prints exactly the literal blocks below.  Every quantity is
%   deterministic, so the two languages must agree to rounding -- including which
%   traversal each curve keeps.
%
%   See also: SRQD, chiral_reference, check_sst_pdist_parity
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: Planar_Curves/ -> matlab/ on path, then setup()
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup();

n_fail = 0;
n_re = 40;
SAME = 1e-6;      % acos resolves angles only down to ~1e-8

%% ---- Part A: chiral_reference -------------------------------------------
% ---- Part A: chiral_reference(16), (n+1)-by-2
exp_a.ref = [
    1.6329258252176806 -0.1127898671524779;
    1.5463426731522087 0.40272991303963096;
    1.0704004042513593 0.6467401902704805;
    0.5325231011851919 0.5782116200387883;
    0.0764389402631612 0.28273891124904094;
    -0.2187263551635974 0.32087941125033176;
    -0.6031483354467069 0.7018049311424334;
    -1.1309959593315773 0.7940366237848672;
    -1.5236218741289238 0.44820117448998625;
    -1.4797901307632484 -0.08504710341736696;
    -1.1646159170950021 -0.529554331298583;
    -0.7424711106739921 -0.8743115082003796;
    -0.22136933014996765 -0.8489441108114387;
    0.20702250040279424 -0.5692871816314248;
    0.7470651722513771 -0.6463999158320091;
    1.2720203960292429 -0.5090087569218779;
    1.6329258252176806 -0.1127898671524779];

ref16 = chiral_reference(16);
n_fail = n_fail + report_abs('A chiral_reference(16) vs Python', ref16, exp_a.ref, 1e-12);
n_fail = n_fail + report_eq('A closure point repeated exactly', isequal(ref16(1,:), ref16(end,:)), true);
n_fail = n_fail + report_abs('A centred', mean(ref16(1:end-1,:), 1), [0 0], 1e-12);

ref = chiral_reference(n_re);
Y = ref(1:n_re,:);
[~,~,~,~,objf] = cycl_procrustes(Y, Y);
[~,~,~,~,objr] = cycl_procrustes(flipud(Y), Y);
n_fail = n_fail + report_eq('A no mirror symmetry (self vs reversal gap > 1e-3)', ...
    (max(objf) - max(objr)) / max(objf) > 1e-3, true);
[~, p_best] = max(objf);
others = objf; others([1 2 n_re]) = [];
n_fail = n_fail + report_eq('A no rotational symmetry (unique seam)', ...
    p_best == 1 && max(others) < 0.99*objf(1), true);

%% ---- Part B: closed curves (mirrors fixture_b in the generator) ---------
% First point repeated last, as contours are, so reversal keeps the start.
t = linspace(0, 2*pi, 200)';
C = cell(1,5); Crev = C; Cmir = C; Cflip = C;
for k = 0:4
    r = 1 + 0.3*cos(2*t + 0.4*k) + 0.2*sin(3*t + 1.1) + 0.1*cos(5*t + 0.3*k);
    c = [r.*cos(t), r.*sin(t)];
    C{k+1} = c;
    Crev{k+1} = flipud(c);                     % traced backwards
    Cflip{k+1} = [c(:,1), -c(:,2)];            % mirror image, same landmark order
    Cmir{k+1} = flipud(Cflip{k+1});            % mirror image, traced the original way
end

S  = SRQD(C,    n_re, 'periodic', 'RefShape', ref);
Sr = SRQD(Crev, n_re, 'periodic', 'RefShape', ref);
Sm = SRQD(Cmir, n_re, 'periodic', 'RefShape', ref);
n_fail = n_fail + report_le('B either: reversal registers to the same point', max_dgr(S, Sr), SAME);
n_fail = n_fail + report_le('B either: mirror image registers to the same point', max_dgr(S, Sm), SAME);

G  = SRQD(C,     n_re, 'periodic', 'RefShape', ref, 'Traversal', 'given');
Gr = SRQD(Crev,  n_re, 'periodic', 'RefShape', ref, 'Traversal', 'given');
Gf = SRQD(Cflip, n_re, 'periodic', 'RefShape', ref, 'Traversal', 'given');
Gm = SRQD(Cmir,  n_re, 'periodic', 'RefShape', ref, 'Traversal', 'given');
n_fail = n_fail + report_le('B given: same-order mirror image coincides', max_dgr(G, Gf), SAME);
n_fail = n_fail + report_eq('B given: the reversal moves every curve', min_dgr(G, Gr) > 1e-2, true);
n_fail = n_fail + report_le('B given: ... to its mirror image traced forwards', max_dgr(Gr, Gm), SAME);
n_fail = n_fail + report_eq('B given: no traversal fields', ...
    ~isfield(G, 'reversed') && ~isfield(G, 'traversal_margin'), true);

% ---- Part B: traversal kept, margin, and sst_pdist upper triangle (i<j)
exp_b.reversed = [
    0.0 0.0 0.0 1.0 1.0];
exp_b.margin = [
    0.011864515707106438 0.007030605514724277 9.134836363496764e-05 0.00762151956121763 0.006975623006550334];
exp_b.dGr = [
    0.11944947536515305 0.21364089808913223 0.08762244987885329 0.050389050407467634 0.10671701069087361 0.06700836411991656 0.15047477489303784 0.1539522451175543 0.23757734453033114 0.10152044082274525];
exp_b.dSPD = [
    0.02092007528973125 0.042946344900810084 0.02761349899273531 0.017292118619210164 0.022682904785194954 0.008031604523283081 0.03715747945485903 0.015475258814522757 0.05964170377178177 0.044245025662404985];

n_fail = n_fail + report_eq('B traversal kept vs Python', double(S.reversed(:)'), exp_b.reversed);
n_fail = n_fail + report_rel('B margin vs Python', S.traversal_margin, exp_b.margin, 1e-6);
[bGr, bSPD] = sst_pdist(S);
n_fail = n_fail + report_rel('B dGr  vs Python', upper_rowmajor(bGr),  exp_b.dGr,  1e-9);
n_fail = n_fail + report_rel('B dSPD vs Python', upper_rowmajor(bSPD), exp_b.dSPD, 1e-9);

%% ---- Part C: open curves ------------------------------------------------
ost = 'not-a-knot';           % an open csape type the Octave shim also knows
s = linspace(-1, 1, 150)';
O = cell(1,5); Orev = O; Omir = O;
for k = 0:4
    c = [s, 0.4*s.^2 + 0.15*s.^3 + 0.05*k*sin(3*s)];
    O{k+1} = c; Orev{k+1} = flipud(c); Omir{k+1} = flipud([c(:,1), -c(:,2)]);
end
c7 = [s, 0.4*s.^2 + 0.15*s.^3 + 0.35*sin(3*s)];
oref = [c7(1:3:end,1), 1.3*c7(1:3:end,2) + 0.2];   % asymmetric, not n_re rows

So  = SRQD(O,    n_re, ost, 'RefShape', oref);
Sor = SRQD(Orev, n_re, ost, 'RefShape', oref);
Som = SRQD(Omir, n_re, ost, 'RefShape', oref);
n_fail = n_fail + report_le('C either: reversal registers to the same point', max_dgr(So, Sor), SAME);
n_fail = n_fail + report_le('C either: mirror image registers to the same point', max_dgr(So, Som), SAME);

Go  = SRQD(O,    n_re, ost, 'RefShape', oref, 'Traversal', 'given');
Gor = SRQD(Orev, n_re, ost, 'RefShape', oref, 'Traversal', 'given');
[~, ~, Rg] = SRQD(O, n_re, ost, 'RefShape', oref, 'Traversal', 'given');
n_fail = n_fail + report_eq('C given: no orthogonal map, as before', ...
    isequal(Rg, repmat(eye(2), [1 1 5])), true);
n_fail = n_fail + report_eq('C given: the reversal moves every curve', min_dgr(Go, Gor) > 1e-2, true);

Sd = SRQD(O, n_re, ost);
Xref1 = planar_reparam(unique_lndmk(O{1}), n_re, ost);
Se = SRQD(O, n_re, ost, 'RefShape', Xref1);
n_fail = n_fail + report_eq('C default reference is the first curve', isequal(Sd.Xstnd, Se.Xstnd), true);
n_fail = n_fail + report_eq('C first curve kept forwards', ~Sd.reversed(1), true);

%% ---- Part D: the mirror-symmetric reference warning ---------------------
tt = linspace(0, 2*pi, n_re + 1)';
circ  = [cos(tt), sin(tt)];
rc    = 1 + 0.55*cos(2*tt) + 0.30*sin(3*tt);   % mirror-symmetric about t = pi/2
symh  = [rc.*cos(tt), rc.*sin(tt)];
seg   = [linspace(-1, 1, n_re + 1)', zeros(n_re + 1, 1)];
wid = 'SRQD:mirrorSymmetricReference';
n_fail = n_fail + report_warn('D circle warns', @() SRQD(C, n_re, 'periodic', 'RefShape', circ), wid, true);
n_fail = n_fail + report_warn('D symmetric harmonics warn', @() SRQD(C, n_re, 'periodic', 'RefShape', symh), wid, true);
n_fail = n_fail + report_warn('D straight segment warns (open)', @() SRQD(O, n_re, ost, 'RefShape', seg), wid, true);
n_fail = n_fail + report_warn('D chiral_reference is silent', @() SRQD(C, n_re, 'periodic', 'RefShape', ref), wid, false);
n_fail = n_fail + report_warn('D ''given'' is silent', ...
    @() SRQD(C, n_re, 'periodic', 'RefShape', circ, 'Traversal', 'given'), wid, false);

%% ---- Part E: refusals ---------------------------------------------------
wq = linspace(1, 2, n_re)'; wq = wq / sum(wq);
n_fail = n_fail + report_err('E asymmetric weights refused (open, either)', ...
    @() SRQD(O, n_re, ost, 'QuadWeights', wq), 'SRQD:asymmetricQuadrature');
n_fail = n_fail + report_err('E unknown Traversal refused', ...
    @() SRQD(C, n_re, 'periodic', 'Traversal', 'ccw'), 'SRQD:badTraversal');
% Closed curves: the cyclic row shift moves the seam only on evenly spaced
% nodes with equal weights, so anything else is refused (both languages).
nq = ((0:n_re-1)'/n_re).^1.2;
n_fail = n_fail + report_err('E uneven nodes refused (closed)', ...
    @() SRQD(C, n_re, 'periodic', 'RefShape', ref, 'QuadNodes', nq), 'SRQD:closedQuadrature');
n_fail = n_fail + report_err('E non-uniform weights refused (closed)', ...
    @() SRQD(C, n_re, 'periodic', 'RefShape', ref, 'QuadWeights', wq), 'SRQD:closedQuadrature');
S0 = SRQD(C, n_re, 'periodic', 'RefShape', ref);
Se = SRQD(C, n_re, 'periodic', 'RefShape', ref, 'QuadNodes', (0:n_re-1)'/n_re, ...
          'QuadWeights', ones(n_re, 1)/n_re);
n_fail = n_fail + report_le('E the even default, spelled out, is accepted and agrees', ...
    max(abs(Se.Xstnd(:) - S0.Xstnd(:))), 1e-10);

%% ---- Part F: sst_tPCA forwards params.ref_shape -------------------------
% An array serves one n_re; a function of n_re serves every n_re of a grid.
% Either must give what SRQD gives with that reference.
pf = struct('traversal', 'either', 'ref_shape', ref);
Sa = sst_tPCA(2, n_re, C(1:3), C(4:5), pf, 'periodic');
Sref = SRQD(C, n_re, 'periodic', 'RefShape', ref);
n_fail = n_fail + report_eq('F an array reference reaches SRQD', ...
    isequal(Sa.Xstnd, Sref.Xstnd(:,:,1:3)), true);
pf.ref_shape = @chiral_reference;
Sh = sst_tPCA(2, n_re, C(1:3), C(4:5), pf, 'periodic');
n_fail = n_fail + report_eq('F a function of n_re gives the same', isequal(Sh.Xstnd, Sa.Xstnd), true);
Sh2 = sst_tPCA(2, n_re + 8, C(1:3), C(4:5), pf, 'periodic');
Sref2 = SRQD(C, n_re + 8, 'periodic', 'RefShape', chiral_reference(n_re + 8));
n_fail = n_fail + report_eq('F the function serves another n_re', ...
    isequal(Sh2.Xstnd, Sref2.Xstnd(:,:,1:3)), true);

%% ---- summary -----------------------------------------------------------
if n_fail == 0
    fprintf('\nPASS: SRQD traversal gate, all comparisons agree.\n');
else
    fprintf('\nFAIL: %d comparison(s) disagree.\n', n_fail);
end

end

%% ------------------------------------------------------------------------
function v = dgr(A, B)
%DGR  Grassmannian distance between the column spans of A and B.
[qa, ~] = qr(A, 0); [qb, ~] = qr(B, 0);
sv = svd(qa' * qb); sv = min(max(sv, -1), 1);
v = norm(acos(sv));
end

function v = max_dgr(S1, S2)
v = 0;
for i = 1:size(S1.Xstnd, 3)
    v = max(v, dgr(S1.Xstnd(:,:,i), S2.Xstnd(:,:,i)));
end
end

function v = min_dgr(S1, S2)
v = inf;
for i = 1:size(S1.Xstnd, 3)
    v = min(v, dgr(S1.Xstnd(:,:,i), S2.Xstnd(:,:,i)));
end
end

%% ------------------------------------------------------------------------
function v = upper_rowmajor(Dm)
%UPPER_ROWMAJOR  Strict upper triangle in numpy.triu_indices order.
N = size(Dm, 1); v = zeros(1, N*(N-1)/2); k = 0;
for i = 1:N-1
    for j = i+1:N
        k = k + 1; v(k) = Dm(i,j);
    end
end
end

%% ------------------------------------------------------------------------
function nf = report_rel(name, got, expected, rtol)
%REPORT_REL  Relative comparison at a documented tolerance.
got = double(got(:)'); expected = double(expected(:)');
if numel(got) ~= numel(expected)
    fprintf('FAIL  %s: %d values, expected %d\n', name, numel(got), numel(expected));
    nf = 1; return;
end
rel = max(abs(got - expected) ./ max(abs(expected), realmin));
if rel <= rtol
    fprintf('pass  %s  max rel = %.3e  (tol %.0e)\n', name, rel, rtol);
    nf = 0;
else
    fprintf('FAIL  %s  max rel = %.3e exceeds %.0e\n', name, rel, rtol);
    nf = 1;
end
end

function nf = report_abs(name, got, expected, atol)
%REPORT_ABS  Absolute comparison, for quantities that may sit near zero.
got = double(got(:)'); expected = double(expected(:)');
if numel(got) ~= numel(expected)
    fprintf('FAIL  %s: %d values, expected %d\n', name, numel(got), numel(expected));
    nf = 1; return;
end
dev = max(abs(got - expected));
if dev <= atol
    fprintf('pass  %s  max |diff| = %.3e  (tol %.0e)\n', name, dev, atol);
    nf = 0;
else
    fprintf('FAIL  %s  max |diff| = %.3e exceeds %.0e\n', name, dev, atol);
    nf = 1;
end
end

function nf = report_le(name, got, tol)
%REPORT_LE  A non-negative quantity at or below a documented tolerance.
if got <= tol
    fprintf('pass  %s  %.3e  (tol %.0e)\n', name, got, tol); nf = 0;
else
    fprintf('FAIL  %s  %.3e exceeds %.0e\n', name, got, tol); nf = 1;
end
end

function nf = report_eq(name, got, expected)
%REPORT_EQ  Exact comparison.
if isequal(got, expected)
    fprintf('pass  %s\n', name); nf = 0;
else
    fprintf('FAIL  %s\n', name); nf = 1;
end
end

function nf = report_err(name, fn, id)
%REPORT_ERR  The call must raise the named error.
try
    fn();
    fprintf('FAIL  %s: no error raised\n', name); nf = 1;
catch err
    if strcmp(err.identifier, id)
        fprintf('pass  %s (%s)\n', name, id); nf = 0;
    else
        fprintf('FAIL  %s: raised %s, expected %s\n', name, err.identifier, id); nf = 1;
    end
end
end

function nf = report_warn(name, fn, id, expected)
%REPORT_WARN  Whether the call raises the named warning.  The warning is made
%   an error for the duration of the call: lastwarn is not reliable, since
%   code running after the warning may reset it.
st = warning('query', id);
warning('error', id);
got = false;
try
    fn();
catch err
    if ~strcmp(err.identifier, id)
        warning(st.state, id);
        rethrow(err);
    end
    got = true;
end
warning(st.state, id);
if got == expected
    fprintf('pass  %s\n', name); nf = 0;
else
    fprintf('FAIL  %s: warning %s %s\n', name, id, ternary(got, 'raised', 'not raised')); nf = 1;
end
end

function s = ternary(c, a, b)
if c, s = a; else, s = b; end
end
