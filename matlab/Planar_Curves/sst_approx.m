function SST = sst_approx(SST, X0, U_r)
%SST_APPROX  Reconstruct original shapes from a low-rank SST representation.
%
%   SST = SST_APPROX(SST, X0, U_r) takes a structure SST produced by SRQD
%   (or any routine that creates the same fields) and returns the same
%   structure augmented with the tensor SST.Xapprx containing an
%   approximation of each original curve.  The reconstruction proceeds by
%   mapping the low-dimensional coefficient vector back to shape space via
%   the Grassmannian exponential map, aligning the result to the stored
%   standardized shape, and then reapplying the separated scaling and
%   translation.
%
%   Inputs (p = embedding dimension: 2 for planar, 3 for space curves;
%   recovered as size(U_r,1)/n_re):
%     SST   - Struct containing at least the following fields:
%               .Xre   - (n_re-by-p-by-N) tensor of re-parameterized,
%                        scaled and rotated landmark matrices.
%               .Xstnd - (n_re-by-p-by-N) tensor of standardized shapes
%                        (zero-mean, unit-scale) as produced by SRQD.
%               .P     - (p-by-p-by-N) tensor of generalized scaling
%                        matrices pi_inv = L(i)*P(i).
%               .b     - (N-by-p) matrix of translation vectors (curve
%                        barycentres multiplied by length L(i)).
%               .gr_coords - (r-by-N) matrix of Grassmannian normal
%                        coordinates for each curve (e.g., output of
%                        Grassmannian PGA).
%     X0    - (n_re-by-p) Frechet mean standardized shape on the
%             Grassmannian.
%     U_r   - (p*n_re-by-r) matrix whose columns form an orthonormal basis
%             for the r-dimensional tangent subspace used to approximate
%             the SST data (e.g., the first r principal components).
%
%   Outputs:
%     SST   - The input struct enriched with one additional field:
%               .Xapprx - (n_re-by-p-by-N) tensor of approximated original
%                         shapes, reconstructed from the reduced
%                         representation.
%
%   Notes:
%     - For each curve i = 1,...,N the following steps are performed
%       inside a parfor loop:
%       1. Low-dimensional to shape-space mapping:
%            vec_i   = U_r * SST.gr_coords(:,i);
%            shape_i = reshape(vec_i, n_re, p);
%       2. Exponential map on the Riemannian shape manifold:
%            Xeq = Gr_exp(1, X0, shape_i);
%       3. Match to the stored standardized shape:
%            Xeq = procrustes_match(Xeq, SST.Xstnd(:,:,i));
%       4. Apply separated SRQD scaling/rotation/reflections:
%            Xop = procrustes_match(Xeq * SST.P(:,:,i),
%                  SST.Xre(:,:,i) - ones(n_re,p)*diag(SST.b(i,:)));
%       5. Translate:
%            Xapprx(:,:,i) = Xop + ones(n_re,p)*diag(SST.b(i,:));
%     - The routine assumes that SST.gr_coords contains normal coordinates
%       obtained by projecting the standardized shapes onto U_r.
%     - All heavy computations are performed inside a parfor loop;
%       the Parallel Computing Toolbox is recommended.
%
%   Example:
%     SST = sst_approx(SST, X0, U_r);
%     plot(SST.Xapprx(:,1,1), SST.Xapprx(:,2,1));
%
%   See also:
%     SRQD, procrustes_match, Gr_exp
%
%---------------------------------------------------------------------------
%   Authored: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov

N =  size(SST.Xre, 3); n_re = size(SST.Xre, 1); r = size(U_r,2);

% embedding dimension (2 for planar curves, 3 for space curves): U_r is
% (p*n_re)-by-r, so the tangent vector unflattens to (n_re)-by-p.
p = size(SST.Xstnd, 2);

Xapprx = zeros(n_re, p, N);

parfor i = 1:N
    % optimally match r-dim shape over the equivalence class
    Xequiv = procrustes_match(Gr_exp(1,X0,reshape(U_r*SST.gr_coords(:,i),n_re,p)), ...
                              SST.Xstnd(:,:,i));

    % rotate/reflect back into original view
    Xop = procrustes_match(Xequiv*SST.P(:,:,i), SST.Xre(:,:,i) - ones(n_re,p)*diag(SST.b(i,:)));

    % translate to original location
    Xapprx(:,:,i) = Xop + ones(n_re,p)*diag(SST.b(i,:));
end
SST.Xapprx = Xapprx;
