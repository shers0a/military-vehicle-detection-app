# Plan 01: GeoTIFF support and trustworthy movement

## Context

You asked for GeoTIFF support and less false movement, as the base for the world map and Sentinel alerts.
For the first time I tested on **real** images: public US aerial photos of two military yards (Anniston and
Yermo), three dates each. They showed that two things already in `main` do not hold up on real images, so
this plan fixes those too.

**Goal:** upload two GeoTIFFs of the same place and get vehicles with real coordinates, correct areas, and a
list of what arrived and what left that you can mostly trust.

## What I measured

| Finding | Evidence |
|---|---|
| **The documented resolution is wrong.** The training tiles are about 0.15 m/px, not 0.3 | At 0.3, the cars in them would be 10 m long. Areas are now about 4x too large and densities 4x too small |
| **The model misses most vehicles at the wrong scale** | Anniston yard, roughly 60 armoured vehicles: 7 found at 0.3 m/px, **45 after enlarging to 0.15** |
| **The alignment merged in PR #4 fails on real dates** | It refused 5 of 6 real pairs. My simulated changes were too easy |
| **File coordinates fix alignment** | Coordinates plus a small local correction worked on 6 of 6 pairs, consistent to about 0.7 m |
| **Matching vehicles one by one reduces false movement** | Unchanged tiles, relit: 32 false changes down to 20. Cropped: 31 down to 12. Real removals still found: 29 of 36 (28 before) |
| **It works on a real change** | Anniston 2021 (almost empty) to 2025 (full): 4 vehicles, then 50 |
| **0.6 m/px images are too coarse** | Yermo: 6 to 31 found among well over 100 parked vehicles, even enlarged |

## Changes (one commit each, on a new branch `phase2-geotiff` from `main`)

**1. Correct the resolution.**
- `config.py`, `.env.example`, README: the default becomes 0.15 m/px.
- `detection.py`: scale every image to 0.15 m/px before detection, and scale the boxes back. Pad images under
  640 px instead of letting the model enlarge them. Both endpoints use it; `/detect` gets an optional
  resolution setting, also on its page.
- Warn if the source is coarser than 0.35 m/px. Refuse images over 64 megapixels after scaling (about
  1.4 km²), because a pair would exceed the 5 minute limit on CPU.
- Tests: box coordinates survive scaling, padding, warning, limit.

**2. Read GeoTIFF in the service.**
- New `app/geo.py` using `rasterio`: position, resolution in metres (also for files in degrees), 16-bit to
  8-bit, choice of colour bands. A TIFF without coordinates is treated as a normal image.
- `uploads.py`: accept only JPEG, PNG, TIFF, WebP and BMP. Today an uploaded EPS file is handed to
  Ghostscript, which is an unnecessary risk. GDAL may open GeoTIFF only, because some of its other formats
  can reference other files.
- `/detect` and `/tactical-map` also return latitude and longitude. New `/preview` returns a small JPEG, size,
  resolution and position, because browsers cannot display TIFF.
- `schemas.py` and `Core/Dtos/` change together. Tests use small generated GeoTIFFs (metres, degrees, 16-bit,
  no coordinates, damaged).

**3. GeoTIFF in the UI.**
- `UploadPanel.razor`, `ObjectDetection.razor`, `TacticalMap.razor`: accept `.tif`, show the preview and
  position, and fill in the resolution from the file.

**4. Alignment that works on real dates.** In `alignment.py`:
- **Both files have coordinates:** place T1 by its coordinates, then correct the last few metres by comparing
  edges in many small areas. If that correction is not convincing, use the coordinates alone and say so.
- **Otherwise:** stronger feature matching (more points, contrast correction). It handled 3 of the 4 real
  pairs I tried. The 15-point limit stays: unrelated tiles reached at most 7.
- Tests: the existing ones, plus shifted coordinates, a wrong location and no overlap.

**5. Match vehicles instead of subtracting counts.** In `tactical.py`:
- Pair each vehicle with the one at the same spot on the other date. Before reporting a change, check whether
  the other date has a weaker detection there (confidence 0.1 or more).
- Return and show **arrived** and **left** separately. Today, one arriving and one leaving the same sector
  shows as 0.
- Tests: unchanged, moved, swapped and weakly detected vehicles.

Reused: `run_sliced_detection`, `filter_by_confidence`, `Alignment.inside_overlap`, `find_covered_sectors`.

## Limits after this work
- **About a quarter of the armoured vehicles in the test yard are still missed**, and many are given the wrong
  class. Only retraining with more data fixes that, and it needs a GPU.
- **Some false movement remains:** about 1 per 10 vehicles on relit, unchanged tiles.
- **Without coordinates,** pairs from different seasons or small areas will often still be refused.
- File coordinates can be off by metres (up to 1.9 m measured here).
- Enlarging makes detection up to 4x slower for 0.3 m/px images. My vehicle counts in the yards are by eye.
- `rasterio` adds roughly 100 MB to the container.

## Not included
World map, Sentinel data, database, retraining. The test photos stay out of the repo until their license is
confirmed, so the README keeps its synthetic demo.

## Verification
- Both test suites, the web build, and CI with the new dependency in the container.
- The real Anniston and Yermo files through the running app, on both pages, compared with the numbers above.
- Regression: tile AUAU010001 must still give 30 objects at 0.35.
- `/finish-step` at the end, before asking you about a PR.
