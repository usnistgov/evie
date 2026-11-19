# Reparameterization: the closure convention and the accuracy it buys

The SST pipeline begins by resampling each curve at `n_re` landmarks equispaced
in **arc length**. Everything downstream — the Grassmannian point, the SPD
factor, every distance and every MMD — is a function of that resampling. This
file states the convention it follows and the accuracy it achieves.

Implementations: `matlab/Planar_Curves/planar_reparam.m` and
`python/evie/planar_curves/arc_length_reparam.py`. Gates:
`matlab/Planar_Curves/check_reparam_convergence.m` and
`python/tests/test_reparam_convergence.py`.

## 1. Closure: raw, or implied by periodicity

> Closure is **raw** — the caller supplied the `n+1`'th point duplicating the
> first — **or implied** by selecting a periodic spline. **A periodic spline
> always means a closed curve.** There is no third state.

Consequences, all enforced rather than assumed:

- The raw condition is detected **before** the duplicate-removal step
  (`unique_lndmk` / `unique_arc`) and re-asserted **after** it. Today `'arc'`
  mode happens to leave the seam alone — it removes *consecutive* duplicates,
  and the seam duplicates the *first* point, not the previous one — but nothing
  in that routine knows the seam is special, so the invariant deliberately does
  not rest on that behavior.
- With `CONDS/stype == 'periodic'`, an open curve is closed automatically.
- A periodic curve still open after that step **raises**. It is an internal
  inconsistency, not user input to be quietly accepted.
- `SRQD` derives its `CLSD` / `closed` flag from the same rule, and the periodic
  test is **not** nested inside the reference-shape guard in either language.
- **`gauge` is taken *after* closure**, so the seam segment counts toward the
  maximum chordal length.

The convention lives in `planar_reparam.m` / `arc_length_reparam.py` and nowhere
else. Maintaining it at call sites instead is how two demos in the same
directory came to disagree about whether a closed curve needed its seam passed
explicitly.

### Reading `L` alongside `gauge`

Closing does **not** append the straight chord. The periodic spline returns
along a smooth segment that bulges past it, so on a unit semicircle `L` goes
3.1416 → 5.5598, not to π + 2 = 5.1416. **`gauge` is chordal; `L` follows the
spline.**

## 2. Order of accuracy: O(h⁴)

Arc length converges at the cubic-spline rate. Refining the sampling of an
ellipse (a = 1.4, b = 0.5, exact perimeter 6.3088385350476734), both languages
agree:

| samples m | relerr(L) | ratio |
|---|---|---|
| 30  | 8.209e-06 | –    |
| 60  | 3.562e-07 | 23.0 |
| 120 | 1.936e-08 | 18.4 |
| 240 | 1.166e-09 | 16.6 |
| 480 | 7.163e-11 | 16.3 |
| 960 | 4.80e-12  | 14.9 |

Ratio ≈ 2⁴ = 16 per doubling. A ratio near 8 means one order has been lost.

### The gates assert the *rate*, not a tolerance

This is deliberate and worth preserving. A cubic-spline scheme that degrades to
O(h³) still converges — it is simply ~80× less accurate at m = 60 — so **any
fixed tolerance loose enough to pass the working implementation would absorb an
order loss permanently and silently.** The gates therefore require ratio > 12, a
threshold chosen to sit between 8 and 16 so that losing an order fails and
keeping it passes.

The Octave `csape` shim is a true periodic spline built by periodic extension:
end-condition influence decays as |√3 − 2|ᵏ ≈ 0.268ᵏ per knot, so ~25 knots of
overlap puts it below machine precision. MATLAB's own `csape(...,'periodic')` is
genuine and needs no shim.

## 3. What this means for SST as a representation

Fed the same curves, the two languages agree to **~1e-14** on the
`check_gmmd_parity` grid fixture — machine precision.

The honest scope claim, a property of the method rather than of any
implementation:

**SST coordinates describe the *sampled* curve.** Two different but individually
valid reparameterizations of the same continuous shape give different points on
Gr(d, n_re), and they agree only as fast as the reparameterization converges —
here O(h⁴) in the input sampling. This is true of any landmark-based shape
representation. It is not a weakness peculiar to SSTs, and it is not
ill-posedness: both implementations converge to the same continuum object, which
is exactly what §2 demonstrates.

Note what that implies about tolerances. If two languages disagree at a level a
tolerance has to accommodate, the tolerance is describing a difference in the
mathematics, not in the arithmetic — and it will outlive anyone's memory of why
it was set. Prefer machine precision and a failing gate.

### A benign difference that remains

The PGA basis **sign convention** differs between the languages. This one is
genuinely inconsequential: both ensembles are expressed in the same basis, so
flipping a coordinate axis is an isometry of the pair and leaves every distance
and every MMD unchanged. Do not "fix" it.

## 4. Related conventions

- Both languages default the periodic reference shape to `curves[0]` / `CRV{1}` —
  the **first** curve, deterministically. It is not sampled at random.
- The MMD-side scaling conventions live in [`mmd-conventions.md`](mmd-conventions.md).
