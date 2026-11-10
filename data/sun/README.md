# Solar demo image (SDO/AIA 193)

One extreme-ultraviolet image of the solar corona from NASA's **Solar Dynamics
Observatory**, AIA 193 Å channel, 2048 × 2048 JPEG:

```
data/sun/latest_2048_0193_1218.jpg      2024-11-26 23:47:41 UT
```

This is the lead single-dataset demo. A single frame segments into hundreds of
closed level-set boundaries, so one file is already an ensemble — the shortest
path to a meaningful first run.

## Attribution

> Courtesy of **NASA/SDO and the AIA, EVE, and HMI science teams.**
> <https://sdo.gsfc.nasa.gov/>

NASA imagery is generally not copyrighted and carries no licence condition, but
credit is **requested** when it is reproduced — please carry the line above in
any figure, talk or paper using this frame.

## ⚠ This directory holds exactly one image, and that is load-bearing

Notebooks 02, 04 and 05 segment the **whole directory** (`DATA_PATH/'sun'`), not
the file, and their stored outputs record `from 1 images (1 groups)`. Adding a
second image here changes what that code produces and silently invalidates every
curated figure in those notebooks. The file must also not be renamed.

New solar frames belong in [`data/sun_temporal/`](../sun_temporal/README.md),
which is the two-ensemble comparison set.

## Refetching

`scripts/NASA_SDO.sh` fetches the latest frame, or the archived frame nearest a
UTC time with `--at "YYYY-MM-DD HH:MM"`. Note that this particular frame is
**no longer refetchable**: the SDO browse archive's retention is patchy and
2024-11-26 is no longer held. It survives only because it is committed.
