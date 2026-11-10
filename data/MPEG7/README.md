# MPEG-7 CE-Shape-1 silhouettes — two-class subset

Forty binary shape silhouettes, twenty per class, used as the **two-sample
comparison demo**: the ensembles differ by shape *class* rather than by
acquisition time, which makes them the clearest illustration of what the MMD
test is measuring.

```
data/MPEG7/
  apples/   apple-1.png … apple-20.png     20 images
  bats/     bat-1.png   … bat-20.png       20 images
```

## Getting the images

**This dataset is not redistributed with the code** — see the terms section
below for why. Fetch it from the author's own server:

```bash
./scripts/fetch_mpeg7.sh
```

The script downloads the 2.2 MB archive, extracts the `apple` and `bat`
classes, and converts them to PNG. It **skips anything already in place**, so
running it when the images are present costs nothing and touches no files.

## Source

MPEG-7 Core Experiment CE-Shape-1, Part B — the standard closed-contour shape
retrieval benchmark introduced in:

> L. J. Latecki, R. Lakämper and U. Eckhardt,
> "Shape descriptors for non-rigid shapes with a single closed contour",
> *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2000,
> pp. 424–429.

The full Part B set is 1400 images across 70 classes of 20. **Only two classes
are used here** — `apple` and `bat` — because two ensembles is what the
two-sample workflow consumes, and 40 small silhouettes are enough to
demonstrate it.

## Terms: no licence accompanies this dataset

CE-Shape-1 has circulated as a community benchmark since 2000 and is mirrored
widely, but it was released as an MPEG-7 core-experiment dataset rather than
under any stated licence. Checked directly: the distributed archive contains
**no LICENSE, README or copyright notice of any kind**, and the author's
download page carries no terms of use. There is therefore no grant of
redistribution to rely on.

The response is to **not redistribute it**. `scripts/fetch_mpeg7.sh` downloads
from the author's server, so the copy on your disk arrives from the origin
rather than second-hand. That keeps a settled position on every dataset here:

| dataset | terms | how it arrives |
|---|---|---|
| `data/sun`, `data/sun_temporal` | NASA imagery — generally not copyrighted; credit requested | shipped |
| `data/ice_ebsd` | CC BY 4.0; attribution is a condition of use | fetched (too large to commit) |
| `data/MPEG7` | **none stated** | fetched (nothing to redistribute under) |

Note the two fetch cases are not the same argument. Ice EBSD *could* be
redistributed and simply is not, because the scans run 26–486 MB. These
silhouettes are tiny; they are fetched because no one has granted the right to
pass them on.

## Provenance of *these particular files*

The CE-Shape-1 originals are GIF. **These are PNG conversions**, and they are
stored as **3-channel RGB** even though the content is bilevel. That detail is
load-bearing, not cosmetic: under Octave a bilevel PNG reads as a 3-channel
`logical` array, which `rgb2gray` rejects outright, so `import_and_segment`
handles the conversion itself. Sizes vary per image (19 distinct sizes across
the 40 files); they are not padded to a common frame.

The conversion is `Image.open(gif).convert("RGB")` and is **pixel-exact** — it
reproduces the images the demos were written against, so the curve counts below
hold regardless of how you obtained them. It is *not* byte-exact: PNG encoders
differ, which is why the fetch script never overwrites a file that is already
there.

## Using them

**`seg_type='mask'`, not `'morph'`.** `morph` is a top-hat, i.e. a *texture*
operator, and a bilevel silhouette has no texture — it shatters each shape into
roughly four fragments (174 curves from 40 images) instead of tracing its one
outline. `mask` returns 40 curves from 40 images, which is the intent.

**`keep_border=True` is mandatory here.** Nine of the twenty bats run off the
image frame. Without it those shapes are discarded and the ensembles arrive as
20 apples against 11 bats — an imbalance produced by the very shape difference
the test is supposed to be measuring.

```bash
evie-mmd-g2image --data-path data/MPEG7 --seg-type mask --keep-border
```

`matlab/Img_Seg/check_sweep_mask_parity.m` is a cross-language parity gate that
runs on this directory. It reports what to do and exits cleanly when the images
are absent, so fetch them first if you want to run it.
