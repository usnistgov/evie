function [r, n_re] = witness_cell(r_vals, nre_vals, rslt)
%WITNESS_CELL  The (r, n_re) grid cell whose witness SHAPEMMD returns.
%
%   [R, N_RE] = WITNESS_CELL(R_VALS, NRE_VALS, RSLT) names the cell of the
%   (r, n_re) grid that SHAPEMMD's WIT1/WIT2 belong to.  SHAPEMMD overwrites
%   WIT1/WIT2 at every cell it tests, in its own loop order (n_re outer,
%   r inner), so they belong to the last cell, in that order, whose RSLT is
%   not NaN.  R and N_RE are empty when no cell was tested (and WIT1 is
%   empty).
%
%   RSLT is SHAPEMMD's (numel(R_VALS) x numel(NRE_VALS) x nTests) array, in
%   which skipped cells stay NaN.  The SST1/SST2 that SHAPEMMD returns come
%   from the last n_re that built an SST, which is not always this cell's
%   n_re: a column whose r values all exceed d*(n_re - d) builds an SST and
%   tests nothing.
%
%   PLOT_WITNESS names this cell in its titles ('Cell' option).
%
%   Python twin: evie.mmd.witness_cell.  Gate: check_witness_cell_parity.
%
%   See also: shapemmd, plot_witness, pMMD
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

n_r = numel(r_vals);
n_n = numel(nre_vals);
if size(rslt, 1) ~= n_r || size(rslt, 2) ~= n_n
    error('witness_cell:shape', ...
          'rslt has size %s; expected %d x %d x nTests for this grid', ...
          mat2str(size(rslt)), n_r, n_n);
end
tested = ~all(isnan(rslt), 3);      % n_r x n_n

r = [];
n_re = [];
for j = n_n:-1:1
    for i = n_r:-1:1
        if tested(i, j)
            r = r_vals(i);
            n_re = nre_vals(j);
            return;
        end
    end
end

end
