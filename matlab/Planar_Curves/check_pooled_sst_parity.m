function n_fail = check_pooled_sst_parity()
%CHECK_POOLED_SST_PARITY  Cross-language gate for pooled_sst.
%
%   N_FAIL = CHECK_POOLED_SST_PARITY() runs pooled_sst on three small
%   ensembles of closed curves in closed form, with chiral_reference as the
%   one reference, and compares against the Python reference
%   (evie.planar_curves.pooled_sst), embedded below as literals.  It compares
%   what a PGA basis's sign convention cannot change: each sample's group,
%   geodesic distance from the mean, the two radii and dProd, and the Gram
%   matrices of the two sets of normal coordinates.  Also: the size of every
%   field, the two refusals, and that the default reference is SRQD's own
%   default (the first curve).  Returns the number of failed comparisons
%   (0 = all pass).  Octave-compatible.
%
%   Expected values generated 2026-11-18 by
%     python/scripts/gen_pooled_sst_parity_fixture.py
%   which prints exactly the literal block below;
%   python/tests/test_pooled_sst_parity.py checks that the literals still
%   come out of Python, so neither language can drift silently.  Re-run the
%   generator and update the literals only when the definition of pooled_sst
%   changes.
%
%   See also: pooled_sst, SRQD, sst_tPCA
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

% bootstrap: Planar_Curves/ -> matlab/ on path, then setup()
addpath(fileparts(fileparts(mfilename('fullpath'))));
setup();
n_fail = 0;

%% ---- the fixture (mirrors fixture() in the generator) -------------------
M = 64; n_re = 24; r = 4; sizes = [4 3 5]; N = sum(sizes);
t = 2*pi*(0:M-1)'/M;
ens = cell(1, numel(sizes));
for k = 0:numel(sizes)-1
    E = cell(1, sizes(k+1));
    for i = 0:sizes(k+1)-1
        rad = 1.0 + (0.15 + 0.05*k)*cos(2*t + 0.4*i) + 0.08*sin(3*t + 0.3*k + 0.2*i);
        E{i+1} = [rad.*cos(t), (0.8 + 0.05*k)*rad.*sin(t)];
    end
    ens{k+1} = E;
end
P = pooled_sst(ens, n_re, r, 'RefShape', @chiral_reference);

% ---- expected (python/scripts/gen_pooled_sst_parity_fixture.py)
exp.group = [
    0.0 0.0 0.0 0.0 1.0 1.0 1.0 2.0 2.0 2.0 2.0 2.0];
exp.dist = [
    0.03627073668377399 0.023988844134045957 0.030189072282246775 0.043657330229940124 0.03864063437868942 0.021541808072586432 0.049120754043580864 0.063443627862905 0.032529813474276456 0.038319616606572716 0.04448171828644787 0.037116137647244855];
exp.dGr = [
    0.03601002490966733 0.023452901880512574 0.02962442163663706 0.043159083859288405 0.038398050512008806 0.0213933079171227 0.04907794906275976 0.06343916328471376 0.03222778737534399 0.03765317990367775 0.04412692621202141 0.03682651205272648];
exp.dSPD = [
    0.05796046466751413 0.0658698050042117 0.05856836701527365 0.07580985752624485 0.052725233630045894 0.014437041744037891 0.05418783016984352 0.07414959876646281 0.052543000779682984 0.05238895759525412 0.06581595366229157 0.053914715458918544];
exp.dProd = [
    0.9522301350328182 0.9442601190339959 0.9027334825543004 1.2094786351100508 0.9219906688494093 0.3872822428831507 1.0532855892143036 1.39881343273681 0.8593298911040936 0.9109558641564007 1.1124528256470771 0.918021547803575];
exp.gram_gr = [
    -0.00021214542024137456 0.0006962923477425712 -0.0008757956469524868 -0.0009759297917091356 0.0004632259809325771 0.0014332958180569633 -0.0018888500826668515 -0.0006138152514780367 0.0007311186088696648 0.0007202650928478038 -0.0007743835497462496 3.11579241185329e-05 0.0007352660061582785 0.0006195265577196305 -1.414380700953489e-05 -0.0006692911220216792 0.0005361569393569893 3.474879114393285e-05 -0.0005506880227442654 -0.0008136058424662976 -0.00024702061074554163 0.00020402573254001244 -0.0007672768809012313 -8.43577130333623e-05 0.001107403325457925 -0.0015864966813515099 -0.0009289204495610686 -0.0002481030602515038 0.0006927809337328852 5.888164072475992e-06 0.0008105155656537897 -0.000652295912405619 -0.0009640867244623423 0.0009403185964236582 -0.0003172140323717701 -0.0016048457144053347 -0.0007820657534036957 0.0006434713637868711 -3.5431716929969174e-05 -0.0018383940117003385 0.002230314161411272 0.0008531406548763184 -0.0005596175407523594 -0.0016103351660471414 -0.00020092211474012357 0.00011254999867814101 -0.00024224131590008872 0.00022717262863522063 0.0006376489122075048 -0.00017070218053027048 -0.0006990984984913417 -0.0029155960249853505 -0.0011997932786514459 0.0006572192205816152 0.0018838286118253182 -1.5780897120166804e-05 0.0016065242128548234 -0.0006775706807591715 -0.0021833945156069273 0.00015630795318032125 0.0003865303765879846 -0.0008557972915432865 -0.00023120663953762085 0.0004879167991360053 -0.0006773708554729785 0.0006839236953178527];
exp.gram_spd = [
    0.0017242901286631475 0.003172173969927854 0.0016311399007149338 -0.0009716905680219567 0.00031519182288239274 0.001491751091915724 -0.0035120620254924483 -0.002492268198611486 -0.001605697684527298 -0.001129794821147823 -0.001982449080776556 0.0018654051503312371 0.004185905062820407 0.0022140241503909902 9.161439632203828e-05 -0.0019482012518005898 -0.00011828448035288485 -0.0017824904289501793 -0.0033117574947463956 -0.004234318218024321 -0.0030250182259458033 0.0026158694909241146 -0.0011237829213380482 2.027813773386197e-05 0.0014655324472093913 -0.0038492558394792884 -0.0029803608675050496 -0.001965667595253813 -0.0011291122231542325 -0.0015213333642313176 0.0013653243855794193 -0.00046555085809684506 -0.0014154011658341502 -0.0013825343163982044 -0.002894909777782345 -0.003754370949503352 -0.003710532393290711 -0.0019220738772825396 0.00010931045048301749 -0.002791273727823189 0.0029471221520879 0.0008811866947538241 -0.0012281380196361852 -0.002720539856893203 -0.0014614930009254192 3.6675179846445865e-05 5.856413569707839e-05 0.00016209991907979938 8.127311417735279e-05 -0.0001546234580710105 -0.00046326101437309524 -0.003260085281696877 -0.001055612968462428 0.0010797011155630675 0.002479528119319758 0.0009810655032471106 0.003278083383111804 0.0008972207117311131 -0.0008934845364277464 0.00033655309999173073 0.001948031082206696 0.001103597977880101 0.001071876253345153 0.003046502665734477 0.002068300176336635 0.003011036987597332];

%% ---- against Python ------------------------------------------------------
RTOL = 1e-10;   % normwise, relative to the largest entry; measured 1e-13 (Octave 10.3)
n_fail = n_fail + report_eq('group, numbered from 1 here and from 0 in Python', ...
    isequal(P.group(:)' - 1, exp.group), true);
n_fail = n_fail + report_rel('dist     vs Python', P.dist, exp.dist, RTOL);
n_fail = n_fail + report_rel('dGr      vs Python', P.dGr, exp.dGr, RTOL);
n_fail = n_fail + report_rel('dSPD     vs Python', P.dSPD, exp.dSPD, RTOL);
n_fail = n_fail + report_rel('dProd    vs Python', P.dProd, exp.dProd, RTOL);
n_fail = n_fail + report_rel('gram_gr  vs Python', upper_rowmajor(P.gr_coords' * P.gr_coords), ...
    exp.gram_gr, RTOL);
n_fail = n_fail + report_rel('gram_spd vs Python', upper_rowmajor(P.spd_coords' * P.spd_coords), ...
    exp.gram_spd, RTOL);

%% ---- shapes, refusals, the default reference ----------------------------
n_fail = n_fail + report_eq('field sizes', ...
    isequal(size(P.gr_coords), [r N]) && isequal(size(P.spd_coords), [3 N]) && ...
    isequal(size(P.dist), [N 1]) && isequal(size(P.dProd), [N 1]) && ...
    isequal(size(P.X0), [n_re 2]) && isequal(size(P.P0), [2 2]) && ...
    isequal(size(P.srqd.Xstnd), [n_re 2 N]) && isequal(size(P.ref_shape), [n_re+1 2]), true);
n_fail = n_fail + report_err('an empty ensemble is refused', ...
    @() pooled_sst({ens{1}, {}}, n_re, r), 'pooled_sst:emptyEnsemble');
n_fail = n_fail + report_err('fewer than 3 curves are refused', ...
    @() pooled_sst({ens{1}(1:2)}, n_re, r), 'pooled_sst:tooFewCurves');
% 'given' here: the fixture's first curve is mirror-symmetric, which only
% matters (and only warns) under 'either'.
Pd = pooled_sst(ens, n_re, r, 'Traversal', 'given');
Sd = SRQD([ens{:}], n_re, 'periodic', 'Traversal', 'given');
n_fail = n_fail + report_eq('the default reference is SRQD''s own default', ...
    max(abs(Pd.srqd.Xstnd(:) - Sd.Xstnd(:))) < 1e-12, true);

if n_fail == 0
    fprintf('\nPASS - pooled_sst agrees with Python.\n');
else
    fprintf('\nFAIL: %d comparison(s) disagree.\n', n_fail);
end

end

function v = upper_rowmajor(G)
%UPPER_ROWMAJOR  Strict upper triangle, row by row (numpy's triu_indices order).
    n = size(G, 1);
    v = zeros(1, n*(n-1)/2);  k = 0;
    for i = 1:n-1
        for j = i+1:n
            k = k + 1;  v(k) = G(i, j);
        end
    end
end

function nf = report_rel(name, got, expected, rtol)
    err = max(abs(got(:) - expected(:))) / max(abs(expected(:)));
    nf = double(~(err <= rtol));
    fprintf('%s  %s  %.3g  (tol %.0e)\n', ternary(nf == 0, 'pass', 'FAIL'), name, err, rtol);
end

function nf = report_eq(name, got, expected)
    nf = double(~isequal(got, expected));
    fprintf('%s  %s\n', ternary(nf == 0, 'pass', 'FAIL'), name);
end

function nf = report_err(name, fn, id)
    try
        fn();
        got = '(no error)';
    catch err
        got = err.identifier;
    end
    nf = double(~strcmp(got, id));
    fprintf('%s  %s  (%s)\n', ternary(nf == 0, 'pass', 'FAIL'), name, got);
end

function s = ternary(c, a, b)
    if c, s = a; else, s = b; end
end
