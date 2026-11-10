# Solar temporal comparison set (SDO/AIA 193)

Three extreme-ultraviolet frames of the solar corona from NASA's **Solar
Dynamics Observatory**, AIA 193 Å channel, 2048 × 2048 JPEG, arranged as **two
ensembles**:

```
data/sun_temporal/
  2026-08-29/  20260829_000717_2048_0193.jpg    00:07:17 UT    t0
               20260829_055753_2048_0193.jpg    05:57:53 UT    t0 + 5h50m
  2026-08-30/  20260830_000741_2048_0193.jpg    00:07:41 UT    t0 + 24h00m
```

## Attribution

> Courtesy of **NASA/SDO and the AIA, EVE, and HMI science teams.**
> <https://sdo.gsfc.nasa.gov/>

NASA imagery is generally not copyrighted and carries no licence condition, but
credit is **requested** when it is reproduced — please carry the line above in
any figure, talk or paper using these frames.

## Why two subdirectories

Subdirectory names are ensemble labels, and both `evie` and `mmdG2Image` infer
the two ensembles automatically **only when exactly two exist** — more than two
is an error rather than a silent choice, and loose files at the top level would
become a third group called `root`. Two directories is therefore not a stylistic
choice; it is what makes this directory work as a two-sample dataset with no
further configuration:

```bash
python -m evie --quick_compare --dir data/sun_temporal
```

```matlab
img_dir = fullfile(DATA_PATH, 'sun_temporal');   % in mmdG2Image.m
```

## The design

The split is one day against the next. The `2026-08-29` ensemble holds two
frames about six hours apart, which gives that ensemble genuine internal
variability; `2026-08-30` is the same time of day, 24 hours after `t0`.

So the question the set poses is whether a day of coronal evolution separates
the shape distributions by more than six hours of it does.

⚠ **That is a hypothesis, not a measured result.** Nobody has run the test on
these frames yet, and this README deliberately reports no counts or statistics —
whatever separates these ensembles is for `shapemmd` to establish and for the
run to report, not for a data README to assert in advance.

## Refetching

These files are exactly what `scripts/NASA_SDO.sh` returns:

```bash
./scripts/NASA_SDO.sh --at "2026-08-29 00:00"    # -> 20260829_000717_...
./scripts/NASA_SDO.sh --at "2026-08-29 06:00"    # -> 20260829_055753_...
./scripts/NASA_SDO.sh --at "2026-08-30 00:00"    # -> 20260830_000741_...
```

`--at` selects the **nearest available** frame and prints how far off it landed;
the browse archive runs at roughly a 10-minute cadence, so an exact hit is not
expected and the filename carries the real observation time.

⚠ **The browse archive is not complete history.** Retention is patchy — checked
2026-09-01, both dates above held 144 frames of `2048_0193`, while 2024-11-27,
2025-09-15 and 2026-03-15 held none. That is why this set starts from a fresh
`t0` rather than bracketing the 2024 frame in [`data/sun/`](../sun/README.md).
For guaranteed historical coverage, request the science data itself from JSOC
(for example through `sunpy`) rather than these browse renderings.
