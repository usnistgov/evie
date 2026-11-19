function SST_sub = sst_subset(SST, idx)
%SST_SUBSET  Extract a subset of samples from an SST struct.
%
%   SST_SUB = SST_SUBSET(SST, IDX) returns a new SST struct containing
%   only the samples indicated by IDX.  IDX may be a logical vector of
%   length N or an integer index vector.
%
%   The function iterates over every field present in SST and
%   downselects along the sample dimension.  Fields are classified by
%   their dimensionality:
%
%     3-D arrays (n x m x N)  — indexed along dim 3  (Xre, Xstnd, P, Xapprx)
%     2-D arrays (N x m)      — indexed along dim 1  (b, evals)
%     2-D arrays (m x N)      — indexed along dim 2  (gr_coords, spd_coords)
%     Column vectors (N x 1)  — indexed along dim 1  (dGr, dSPD, dProd)
%     Scalars / other          — copied unchanged     (clsd_cond, etc.)
%
%   The sample count N is inferred from SST.Xstnd (required field).
%
%   Inputs:
%     SST - SST struct as produced by SRQD and enriched by the pipeline.
%     idx - Logical (N x 1) or integer index vector selecting samples.
%
%   Output:
%     SST_sub - SST struct with only the selected samples.
%
%   Example:
%     keep = SST.dProd < 0.5;
%     SST_small = sst_subset(SST, keep);
%
%   See also: SRQD, sst_approx, Gr_PGA
%
%--------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

%% Validate inputs
if ~isfield(SST, 'Xstnd')
    error('sst_subset:missingXstnd', 'SST must contain an Xstnd field.');
end
N = size(SST.Xstnd, 3);

if islogical(idx)
    if numel(idx) ~= N
        error('sst_subset:badLogical', ...
              'Logical index length (%d) does not match sample count (%d).', ...
              numel(idx), N);
    end
else
    if any(idx < 1) || any(idx > N)
        error('sst_subset:outOfRange', ...
              'Integer indices must be in [1, %d].', N);
    end
end

%% Downselect each field
fields = fieldnames(SST);
SST_sub = struct();

for f = 1:numel(fields)
    fn  = fields{f};
    val = SST.(fn);

    if ndims(val) == 3 && size(val, 3) == N
        % 3-D array: sample dimension is dim 3 (e.g. Xre, Xstnd, P, Xapprx)
        SST_sub.(fn) = val(:,:,idx);

    elseif ismatrix(val) && size(val, 1) == N && size(val, 2) < N
        % 2-D array with N rows: sample dimension is dim 1 (e.g. b, evals)
        SST_sub.(fn) = val(idx,:);

    elseif ismatrix(val) && size(val, 2) == N && size(val, 1) < N
        % 2-D array with N columns: sample dimension is dim 2 (e.g. gr_coords,
        % spd_coords)
        SST_sub.(fn) = val(:,idx);

    elseif isvector(val) && numel(val) == N
        % Column or row vector of length N (e.g. dGr, dSPD, dProd)
        SST_sub.(fn) = val(idx);

    else
        % Scalar, string, or non-sample-indexed field — copy as-is
        SST_sub.(fn) = val;
    end
end

end
