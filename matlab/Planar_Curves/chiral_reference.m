function ref = chiral_reference(n_re, n_dense)
%CHIRAL_REFERENCE  A closed reference shape with no rotational and no mirror symmetry.
%
%   REF = CHIRAL_REFERENCE(N_RE) returns the polar curve
%   r(t) = 1 + 0.55 cos 2t + 0.30 sin(3t + pi/4) at N_RE landmarks uniform in
%   arc length, as an (N_RE+1)-by-2 matrix whose last row repeats the first
%   exactly, traced counterclockwise and centered on the mean of the N_RE
%   distinct landmarks.  Pass it to SRQD (4th argument or 'RefShape') for a
%   reproducible chart.
%
%   REF = CHIRAL_REFERENCE(N_RE, N_DENSE) sets the points on the dense polygon
%   whose chord length approximates arc length (default 16384, at which chord
%   and arc length agree to about 1e-7 relative).
%
%   Two symmetries would make SRQD's registration degenerate:
%     - Rotational symmetry ties the cyclic-Procrustes optimum across shifts,
%       so the seam is decided by rounding (a circle is the worst case).  The
%       harmonics 2 and 3 share no common factor, so this curve has none.
%     - Mirror symmetry ties the two traversals under 'Traversal','either':
%       a curve traced backwards is fitted as its mirror image, which a
%       mirror-symmetric reference fits exactly as well as the curve.  The
%       third harmonic's phase pi/4 sits halfway between its two
%       mirror-symmetric values relative to the second (0 and pi/2).
%
%   The amplitudes 0.55 and 0.30 set how decisively the seam is chosen; they
%   were chosen by the radius profile's cyclic autocorrelation.  That measure
%   depends only on the amplitudes, so the phase that removes the mirror
%   symmetry leaves it exactly as it is for the mirror-symmetric
%   1 + 0.55 cos 2t + 0.30 sin 3t.
%
%   Sampled by linear interpolation of the dense polygon's cumulative chord
%   length rather than by a spline, so the Python twin
%   evie.planar_curves.chiral_reference reproduces it to rounding.
%
%   Example:
%     SST = SRQD(curves, 500, 'periodic', chiral_reference(500));
%
%   See also: SRQD, cycl_procrustes
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

if nargin < 2 || isempty(n_dense)
    n_dense = 16384;
end
if n_re < 3
    error('chiral_reference:badInput', 'n_re must be at least 3; got %d.', n_re);
end

t   = linspace(0, 2*pi, n_dense + 1)';
rad = 1 + 0.55*cos(2*t) + 0.30*sin(3*t + pi/4);
xy  = [rad.*cos(t), rad.*sin(t)];
xy(end,:) = xy(1,:);

s = [0; cumsum(sqrt(sum(diff(xy).^2, 2)))];
target = linspace(0, s(end), n_re + 1)';
ref = [interp1(s, xy(:,1), target, 'linear'), interp1(s, xy(:,2), target, 'linear')];
ref(end,:) = ref(1,:);
ref = ref - repmat(mean(ref(1:end-1,:), 1), n_re + 1, 1);
