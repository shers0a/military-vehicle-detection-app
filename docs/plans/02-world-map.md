# Plan 02: World map and saved analyses

## Context

Every analysis is lost when the page closes. This step saves them, shows them on a world map with
statistics, and highlights where the most military vehicles are. Sentinel-2 activity can be added on the
same map later.

**Goal:** analyse a GeoTIFF, enter the date of the photo, press **Save to map**. The new **World Map** page
then shows the latest known state everywhere, the areas with the most vehicles, and what arrived and left.
Setting an earlier date shows the map as it was known then.

## What I measured

| Question | Result |
|---|---|
| **Does the highlight land on real yards, or on treetops?** Three real 600 m scenes, map squares of about 125 m | On the yards. Anniston 2025: the yard's square has 29 vehicles, the next one 9. Yermo 2024: the top 5 squares are all vehicle parks |
| **How much noise is there?** | No forest square had more than 4. In the almost empty Anniston 2021, an industrial square still reached 11 |
| **Would a higher confidence limit help?** (0.5 instead of 0.35) | No. The yard and the noise shrink equally |
| **Is a simple database file enough?** (SQLite) | Yes. 1,000 analyses take 6 MB, and working out the whole map takes under 0.4 s |
| **What does merging double boxes change?** | Test tile AUAU010001: 30 objects become 28. All 18 tiles: 234 become 228 |

## How the map counts

- The world is divided into fixed squares (standard web map squares, zoom 18: 153 m at the equator, 127 m at
  Anniston). For each one, an analysis saves how much ground was seen and which vehicles were on it.
- **Each square shows only its newest photo**, so analysing the same place twice never counts vehicles
  twice. A photo that saw less than half of a square does not replace an older one that saw more.
- **Highlighted:** squares with at least 5 military vehicles, ranked by vehicles per hectare. Neighbouring
  highlighted squares form one area, so that a large yard is not listed several times.

## Changes (one commit each, on a new branch `phase2-world-map` from `main`)

**1. The service reports what it saw per map square.**
- New `app/map_cells.py`: the squares under an image, the hectares seen in each (without empty parts), and
  the vehicles in it. It reuses `GeoReference.to_lon_lat`, `UploadedImage.valid` and `Alignment.shared`.
- `/detect` returns this once and `/tactical-map` for both dates, or `null` for images without coordinates.
  `schemas.py` and `Core/Dtos/` change together.
- `/detect` merges double boxes like the tactical map already does (`tactical._merge_duplicates` moves to
  `detection.py`), so that the page and the map show the same number.
- Tests: hectares add up to the image area, empty parts, rotated files, the 180° meridian, both contracts.

**2. The database.**
- New project `src/MilitaryTrack.Data` (EF Core 10 with SQLite) and `tests/MilitaryTrack.Data.Tests`.
- Saved: name, date, file name, settings, squares, vehicles, and for a comparison what arrived and left.
  Photos are not saved.
- `WorldMapService`: save, list, delete, the state on a date, highlighted areas, totals.
- The file is `data/militarytrack.db`, ignored by git and created at startup. `compose.yaml` keeps it in a
  volume, and the web `Dockerfile` prepares a folder the app may write to.
- Tests: newest photo wins, half-seen squares, same place twice, merging of neighbours, deleting, reopening.

**3. Save to map.**
- A shared `SavePanel.razor` on both analysis pages: optional name and required date. A date in the file name
  (such as `..._20250707.tif`) is filled in as a suggestion.
- It refuses future dates and a T1 earlier than T0, cannot save the same result twice, and explains why an
  image without coordinates cannot be saved.

**4. The World Map page.**
- `WorldMap.razor` with Leaflet 1.9.4 (BSD licence), stored in the project, so no other site serves code to
  the app. The background is OpenStreetMap, as you chose; its address is a setting.
- Shows coloured squares, markers for the highlighted areas (visible when zoomed out), and arrivals and
  departures. "As of" date field.
- Beside the map: vehicles, hectares seen, vehicles by class, the ranked areas (click to zoom, with their
  counts per date), and the saved analyses with delete, which asks first.
- The page always shows the age of the data and says that unseen ground is unknown, not empty.

**5. README, CI and access.**
- README with a screenshot, unless the photo licence is a problem (then with the synthetic pair).
- `compose.yaml` opens both ports only on this computer (`127.0.0.1`). The app has no login, so today anyone
  on your network could open it, and from now on also delete saved data.

## Limits after this work
- **It shows only what you upload.** It is not worldwide or live until imagery comes in automatically.
- **The numbers are the model's:** about a quarter of the armoured vehicles are missed, and a busy industrial
  area can look like a small yard (up to 11 vehicles measured).
- A yard on the border of two squares is split between them, so its density can look lower.
- Images without coordinates cannot be saved. In a comparison, T0 must have them.
- OpenStreetMap needs internet, and its server sees which areas you look at.
- Only three real scenes were tested, all in the US and at only two places.
- Not tried yet: Leaflet inside a Blazor page. That is item 4's main technical risk.

## Not included
Sentinel-2 data, automatic imagery, login, several users, saving photos, place names, typing coordinates for
ordinary photos, retraining.

## Verification
- Both test suites, the build, and CI, including a check that the web container can write its database.
- In the browser with the real model: save Anniston 2021 and 2025 and Yermo 2024. The first highlighted area
  must be a real vehicle park, analysing a photo twice must not change the totals, "as of 2022" must show the
  older Anniston, and everything must survive a restart.
- The map page with 1,000 saved analyses must stay usable; I will report the measured time.
- `/finish-step` at the end, before asking you about a PR.
