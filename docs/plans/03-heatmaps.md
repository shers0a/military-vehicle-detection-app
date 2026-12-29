# Plan 03: Better heatmaps

## Context

The world map coloured fixed squares of about 125 m, so a yard looked like one block. The tactical map drew
its grid below the photos, so it was hard to see which sector is which place.

## What I measured

| Question | Result |
|---|---|
| **How far should a vehicle be spread?** Anniston 2025 and Yermo 2024, 10, 18 and 30 m | 18 m. 10 m breaks yards into spots, 30 m swallows the ground around them |
| **Do single detections stand out?** | No. One vehicle alone is 5 per hectare, the yards reach 42 and 52 |
| **Is it fast enough?** | 2 to 8 ms per drawing with up to 95 vehicles in view |

## Changes

**1. World map.**
- Zoomed in, a smooth heatmap of the vehicle positions with a fixed colour scale. Thin outlines show which
  ground was seen.
- Zoomed out, circles with the number of vehicles, which merge when they would overlap.
- Counting, ranking and the "as of" date stay as they are.

**2. Tactical map.** The sectors are drawn on the T0 photo, lightly tinted, with a dot for each vehicle that
arrived or left. Sectors and dots can be hidden.

**3. Photos coarser than 0.35 m/px** are still analysed, but cannot be saved to the map: the model misses most
vehicles in them, and they could replace a better count of the same place.

**4. Tests, README and new screenshots.**

## Limits

- Detection stays the same. Rows of vehicles that the model misses stay blank, and treetops that it takes for
  vehicles are still shown.
- No changes to the model or the database.

## Verification

- Both test suites, and both pages in the browser with real results, thousands of vehicles in view and 1,000
  saved analyses.
