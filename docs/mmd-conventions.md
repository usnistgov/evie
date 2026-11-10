# MMD scaling conventions

The MATLAB implementation (`matlab/MMD/mmdTestBoot.m`) and the Python port
(`python/evie/mmd/mmd.py`) must agree exactly. This file is the single written
record of what the conventions *are*, so that a future change has to disagree
with something explicit rather than with an assumption.

The gated tree carries a twin on each surface as well —
`matlab/MMD/{gMMD,mmdFromGram,hsicTest}.m` against
`evie.mmd.{gmmd, mmd_from_gram, hsic_test}`, and at the grid level
`matlab/MMD/shapegMMD.m` against `evie.mmd.shape_gmmd` — held to these same
conventions by `matlab/MMD/check_gmmd_parity.m`. That gate compares the
bandwidths, the gate and marginal statistics, and the HSIC statistics; it
deliberately does **not** compare p-values, for the reason in §7.

**One precision regime.** Fed the same coordinates, the same Gram matrices, *or
the same curves*, the two surfaces agree to machine precision. The grid fixture
in `check_gmmd_parity.m` measures ~1e-14. There is no accommodating tolerance,
by design — see [`reparameterization.md`](reparameterization.md) §3.

Two deliberate differences remain:

- The PGA basis **sign convention** differs. This is benign: both ensembles are
  expressed in the same basis, so flipping a coordinate axis is an isometry of
  the pair and leaves every MMD unchanged. Do not "fix" it.
- `gMMD` defaults to *exact* `squaredeuclidean` rather than `mmdTestBoot`'s
  `fastsquaredeuclidean` (§6), because the factorization in §9 is the routine's
  whole contract and the fast expansion is lossy exactly where that matters. It
  is also unavailable in Octave.

In Python these conventions live in three helpers — `_standardize_pair`,
`_resolve_bandwidth`, `_gaussian_gram` — which every routine calls, rather than
being reimplemented per call site.

## 1. Standardization (`stnd`)

| | |
|---|---|
| reference | **X only** — the first ensemble. Y is scaled by X's spread. |
| centering | **none.** The mean is taken to be 0, not the sample mean, because SST coordinates are naturally centered. |
| scale | sample standard deviation with the **N−1** denominator |
| degenerate | zero or non-finite scales are replaced by 1 |

⚠ **The denominator is a cross-language trap.** MATLAB `std(X,0,1)` uses N−1;
NumPy's default `ddof=0` uses N. The difference is a factor of
`sqrt(N/(N−1))` in every coordinate — about 2.6% at N = 20 — and it propagates
into distances, then the median bandwidth, then the kernel. Python must pass
`ddof=1` explicitly. `tests/test_gmmd.py::TestConventions` pins it.

## 2. Bandwidth (median heuristic, `sig = -1`)

- Median over the **pooled** `[X; Y]` sample, not X alone.
- Subsampled to 1000 points **without replacement** when larger.
- `scale = sqrt(median(squared pairwise distances))` — median of *squared*
  distances, then the square root.
- A zero median falls back to `scale = 1` with a warning.

Any other value of `sig` is used verbatim as the bandwidth. That path is
load-bearing rather than decorative: `gmmd` must reuse known per-factor
bandwidths (§9), so it cannot go through the median heuristic.

## 3. Kernel

```
k(a, b) = exp(-||a - b||^2 / scale^2)
```

**There is no factor of 1/2 in the exponent.** A kernel written
`exp(-d^2/(2 s^2))` corresponds to `s = scale/sqrt(2)`.

This matters when quoting a bandwidth in a manuscript. The PMD "Gaussian
instance" remark writes the joint kernel as
`exp(-1/2 (θ-θ')' Σ^{-1} (θ-θ'))` with `Σ^{-1} = blockdiag(σ₁^{-2} I, σ₂^{-2} I)`,
which carries the 1/2. Relative to the code's `σ`, that remark's `σ₁ = σ/sqrt(2)`.
Reconcile before publishing numbers.

## 4. Estimator

The **biased** (V-statistic) squared MMD: full block means *including the
diagonal*,

```
MMD^2 = mean(K^XX) + mean(K^YY) - 2 mean(K^XY)
```

clamped at 0 before the square root. The clamp is not cosmetic — the biased
estimator goes slightly negative from roundoff when the ensembles nearly
coincide, and in MATLAB `sqrt` of a negative returns a *complex* value, which
makes the downstream `>=` comparison silently misbehave.

The estimator is positively biased, so a reported MMD under the null is O(1/N)
rather than 0. This does not affect validity: the permutation null uses the same
biased statistic.

## 5. Null distribution and p-value

The null is a **permutation** of the pooled indices — sampled *without*
replacement — applied simultaneously to the rows and columns of a fixed Gram
matrix, after which the block means are recomputed. No kernel is re-evaluated.

Gretton et al. (2012) call this a permutation **bootstrap**, after the U-statistic
bootstrap of Arcones and Giné (1992); both names circulate for the one scheme.
The function name `mmdTestBoot` reflects that usage — the mechanism is a
permutation.

The p-value is

```
p = (1 + #{null >= observed}) / (1 + B)
```

**Both `1`s are required, and the reason is not cosmetic.** The observed
statistic is itself one of the `B + 1` values realizable under exchangeability,
so it belongs in the reference set. Omitting it understates p by about `1/B`,
admits an impossible p-value of exactly 0, and gives an anti-conservative rather
than exact test.

This is the convention of **Phipson and Smyth (2010)**, *"Permutation P-values
Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly
Drawn"*, Statistical Applications in Genetics and Molecular Biology 9(1):39, and
is proved exactly valid for randomly drawn permutations by **Hemerik and Goeman
(2018)**, *"Exact testing with random permutations"*, TEST 27:811–825.

Resolution of the p-value is `1/(B+1)`. The reported threshold is the
`ceil((1-α)(B+1))`-th order statistic of the null, chosen to agree with that
p-value. Decisions are taken from the p-value (`reject` iff `p <= α`), not the
threshold.

## 6. Distances

- **Python** uses exact `sqeuclidean` for both the median heuristic and the
  kernel.
- **MATLAB** uses exact `squaredeuclidean` for the median heuristic but
  `fastsquaredeuclidean` (the Gram expansion `|a|²+|b|²-2a·b`) for the kernel
  matrices.

The fast form is lossy for near-coincident points and can return small negatives
— another reason the MMD² clamp exists. **Small numerical differences between the
two implementations are expected from this alone** and are not evidence of a
porting error.

## 7. Randomness

- **Python** takes an explicit `seed`. `pmmd` uses `seed` and `seed + 1` for the
  two marginals; `gmmd` uses further offsets for the gate and each HSIC audit, so
  no two channels share a permutation stream.
- **MATLAB** takes `params.seed`, defaulting to 42 so callers that never set it
  keep the historical stream. `pMMD` gives channel `tst` the seed
  `params.seed + tst - 1`, so no two channels of a multi-test procedure share a
  permutation stream; `tst == 1` keeps seed 42 and reproduces the historical
  first-channel run.

Two rules that are easy to violate and hard to notice:

**Permutations are drawn once, up front, from a single stream** — on the client
before any `parfor` in MATLAB, and in `draw_permutations()` before executor
dispatch in Python. Parallel workers carry independent RNG streams that a
client-side seed does not reach, and a JIT-compiled loop cannot use the same RNG
API as an interpreted one. If each executor draws its own permutations, one seed
yields several *individually valid* nulls, and results depend on which optional
package happens to be installed. Every branch must select who does the
arithmetic, never what arithmetic is done. Pinned by
`tests/test_mmd_executor_parity.py`.

**The two surfaces seed independently by default.** With evie's own stream,
matching `seed` across them does not produce matching permutations and is not
meant to. Reproducibility is per-surface; cross-surface gates compare
deterministic quantities only.

**Replaying MATLAB's draws is opt-in.** `permutations='matlab'` (on `pmmd`,
`mmd_test_boot`, `mmd_from_gram`, or `MMDParams` for `shapemmd`) draws exactly
the permutations `mmdTestBoot.m` draws for the same seed:

- **The stream.** `mmdTestBoot.m` calls `rng(seed)`, then makes each draw with
  `[~, ord] = sort(rand(m+n, 1))`. `rng(seed)` seeds MATLAB's default Mersenne
  Twister as `np.random.RandomState(seed)` does, and the uniforms agree
  (checked in MATLAB on 2026-11-04). A stable `argsort` gives `ord` minus one.
- **The channel seeds.** `pMMD.m`'s `42 + tst - 1` gives the SPD channel
  `seed + 1`, which evie already uses.
- **What it refuses.** With `sig = -1` and more than 1000 pooled samples,
  `mmdTestBoot.m` draws the median-heuristic subsample with `randsample` first.
  That draw is not reproduced, so this case raises: pass the bandwidth
  explicitly.
- **What remains.** Even with identical permutations, statistics agree only to
  floating point, because MATLAB builds the kernel with `fastsquaredeuclidean`
  (§6). A decision can differ only where a permuted statistic ties the observed
  one to within that tolerance.

`shapemmd(..., tthresh='thresh')` returns each cell's critical value as the
third output, as MATLAB's `shapemmd.m` does, instead of its p-value. Pinned by
`tests/test_mmd_matlab_permutations.py`.

MATLAB returns the p-values too: `shapemmd.m`'s twelfth output, `pVal`, and
`pMMD.m`'s sixth, `pval`. A study can then store each test's p-value beside
its critical value, and read how close a call was from its own results file
rather than from the console. `pMMD.m` prints "Possibly too close to call" when
`|pval - alpha| <= 1/(shuff + 1)`, the resolution of the permutation p-value.
Checked by `matlab/MMD/check_pmmd_pval.m`.

## 8. Multiplicity

`mmd_test_boot` and `pmmd` apply `alpha` to **each channel as given** — any
correction is the caller's contract. To run the two marginals under a Bonferroni
split, pass `alpha/2`.

`gmmd` is the exception and applies the correction **itself**: the gate spends the
full `alpha`, the marginals `alpha/2` each. Do not pre-halve when calling it.

## 9. The factorization `K_f = K_h ∘ K_q`

`gmmd` builds one pair of Gram matrices and shares them across the gate, the
marginals, and the HSIC audit. The Hadamard product is the finite realization of
the tensor-product kernel on *paired* observations: the SST delivers one `(t, ℓ)`
per curve, so only the diagonal of the Kronecker product is ever populated.

**This is exact only under per-factor bandwidths.** Calling a joint MMD on
concatenated `[T; S]` coordinates with `sig=-1` computes a single *isotropic*
median bandwidth on the product domain and silently forfeits the factorization.
`gmmd` resolves `σ_t` and `σ_s` separately — exactly as the two marginal tests
would — and reuses them everywhere.

Per-coordinate standardization on disjoint coordinate blocks commutes with the
split, so `stnd=True` does not break the identity.
`tests/test_gmmd.py::TestFactorization` pins both facts to machine precision.
