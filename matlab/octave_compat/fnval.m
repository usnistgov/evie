function v = fnval(pp, x)
%FNVAL  Octave wrapper that calls fnval_octave
%
% This function provides fnval functionality in Octave for evaluating
% piecewise polynomials.
%
% See also: fnval_octave, ppval

v = fnval_octave(pp, x);
end
