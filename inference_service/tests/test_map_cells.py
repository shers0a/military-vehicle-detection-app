"""Squares of the world map. At the equator one is 360 / 2**18 degrees wide: 152.87 m."""

from types import SimpleNamespace

import numpy as np
import pytest
import rasterio

from app import map_cells
from app.geo import GeoReference
from app.tactical import Vehicle

from conftest import fake_prediction
from scenes import make_scene
from test_geo import UTM_ORIGIN, tiff_bytes

UTM_16N = rasterio.crs.CRS.from_epsg(26916)
UTM_1N = rasterio.crs.CRS.from_epsg(32601)
GSD = 0.3 / 0.9996
# UTM_ORIGIN is 87 W on the equator: (180 - 87) / 360 * 2**18 = 67720.53 squares east of 180 W.
FIRST_X, EQUATOR_Y = 67720, 2**17


def geo_at(transform=UTM_ORIGIN, crs=UTM_16N):
    return GeoReference(crs, transform, GSD)


def vehicle(x, y, name="Large_Military_Vehicle"):
    return Vehicle(name, 0.8, x, y, 20, is_military=name != "Civilian_Vehicle")


def test_ground_is_split_over_the_squares_without_losing_any():
    cells = map_cells.describe(geo_at(), 1200, 1200, [])  # 360 x 360 m, from the middle of the first square

    assert {(c.x, c.y) for c in cells} == {(FIRST_X + i, EQUATOR_Y + j) for i in range(3) for j in range(3)}
    assert sum(c.observed_ha for c in cells) == pytest.approx((1200 * GSD) ** 2 / 10_000)
    seen = {(c.x - FIRST_X, c.y - EQUATOR_Y): c for c in cells}
    assert seen[1, 1].observed_ratio == pytest.approx(1, abs=0.01)
    assert seen[1, 1].observed_ha == pytest.approx(152.87 * 152.87 * 0.9933 / 10_000, rel=0.01)  # Earth is flattened
    assert seen[0, 1].observed_ratio == pytest.approx(0.47, abs=0.01)  # 67720.53 starts 0.47 before the next one


def test_ground_without_data_was_not_seen():
    seen = np.ones((1200, 1200), bool)
    seen[:, :600] = False

    cells = map_cells.describe(geo_at(), 1200, 1200, [], seen)

    assert sum(c.observed_ha for c in cells) == pytest.approx((1200 * GSD) ** 2 / 20_000)
    assert min(c.x for c in cells) == FIRST_X + 1


def test_rotated_image_only_covers_its_own_ground():
    rotated = UTM_ORIGIN @ rasterio.Affine.rotation(45)

    cells = map_cells.describe(geo_at(rotated), 1200, 1200, [])

    assert sum(c.observed_ha for c in cells) == pytest.approx((1200 * GSD) ** 2 / 10_000)
    assert max(c.observed_ratio for c in cells) == pytest.approx(1, abs=0.01)
    assert len(cells) > 9  # and not the 3 x 3 squares of an upright image


def test_vehicles_are_in_the_square_they_stand_on():
    # The next square begins 0.47 * 152.87 = 71.7 m east: pixel 239.
    cells = map_cells.describe(geo_at(), 600, 600, [vehicle(230, 10), vehicle(250, 10, "Civilian_Vehicle")])

    found = {c.x - FIRST_X: c.vehicles for c in cells if c.vehicles}
    assert list(found) == [0, 1]
    assert (found[0][0].class_name, found[0][0].is_military, found[1][0].is_military) == ("Large_Military_Vehicle", True, False)
    assert found[0][0].longitude == pytest.approx(-87 + 230 * 0.3 / 0.9996 / 111_320, abs=1e-6)


def test_image_across_the_180_degree_meridian():
    # On the equator, zone 1 begins (180 W) at an easting of 166,021 m. This image starts 90 m before.
    west_edge = 166_021 - 90
    cells = map_cells.describe(geo_at(rasterio.Affine(0.3, 0, west_edge, 0, -0.3, 0), UTM_1N), 600, 600, [])

    assert {c.x for c in cells} == {2**18 - 1, 0}
    assert sum(c.observed_ha for c in cells) == pytest.approx((600 * GSD) ** 2 / 10_000)


def test_ground_beyond_the_edge_of_web_maps_is_left_out():
    polar = GeoReference(rasterio.crs.CRS.from_epsg(3995), rasterio.Affine(0.3, 0, -90, 0, -0.3, 90), 0.3)

    assert map_cells.describe(polar, 600, 600, [vehicle(300, 300)]) == []


def test_detect_returns_the_squares_with_confident_vehicles_only(client_with_fake_model):
    data = tiff_bytes(make_scene(width=200, height=100), photometric="RGB", nodata=None)

    body = client_with_fake_model.post("/api/v1/detect", files={"file": ("a.tif", data)}).json()

    (cell,) = body["map_cells"]
    assert (cell["x"], cell["y"]) == (FIRST_X, EQUATOR_Y)
    assert cell["observed_ha"] == pytest.approx(60 * 30 / 10_000, rel=0.01)
    assert len(cell["vehicles"]) == body["total_objects"] == 3
    assert sum(v["is_military"] for v in cell["vehicles"]) == 2


def test_comparison_returns_the_same_ground_for_both_dates(client_with_fake_model, monkeypatch):
    # The left half of T1 has no data, so the first vehicle of T0 is on ground that was not compared.
    scene, clipped = make_scene(), make_scene()
    clipped[:, :300] = 0
    boxes = [fake_prediction("Large_Military_Vehicle", 0.9, [x, 190, x + 20, 210]) for x in (200, 1000)]
    found = iter([boxes, boxes[1:]])
    monkeypatch.setattr(
        "app.detection.run_sliced_detection", lambda *args: SimpleNamespace(object_prediction_list=next(found))
    )

    body = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={
            "file_t0": ("a.tif", tiff_bytes(scene, photometric="RGB")),
            "file_t1": ("b.tif", tiff_bytes(clipped, photometric="RGB", nodata=0)),
        },
    ).json()

    t0, t1 = body["map_cells_t0"], body["map_cells_t1"]
    assert [(c["x"], c["y"], c["observed_ha"]) for c in t0] == [(c["x"], c["y"], c["observed_ha"]) for c in t1]
    assert sum(c["observed_ha"] for c in t0) == pytest.approx(body["total_area_ha"], rel=0.02)
    assert [sum(len(c["vehicles"]) for c in cells) for cells in (t0, t1)] == [1, 1]


def test_comparison_describes_only_the_shared_part_of_two_complete_files(client_with_fake_model):
    # T1 is coarser and lies 90 m further east, so half of T0 is seen on both dates.
    east = rasterio.Affine.translation(90, 0) @ UTM_ORIGIN @ rasterio.Affine.scale(1.5)
    body = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={
            "file_t0": ("a.tif", tiff_bytes(make_scene(), photometric="RGB")),
            "file_t1": ("b.tif", tiff_bytes(make_scene(), photometric="RGB", transform=east)),
        },
    ).json()

    assert sum(c["observed_ha"] for c in body["map_cells_t0"]) == pytest.approx(90 * 180 / 10_000, rel=0.02)
    assert (body["gsd_m_per_px"], body["gsd_t1_m_per_px"]) == pytest.approx((0.3, 0.45), rel=0.01)


def test_images_without_coordinates_have_no_squares(client_with_fake_model):
    data = tiff_bytes(make_scene(), crs=None, transform=rasterio.Affine.identity(), photometric="RGB")
    detected = client_with_fake_model.post("/api/v1/detect", files={"file": ("a.tif", data)}).json()
    compared = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.tif", data), "file_t1": ("b.tif", data)}
    ).json()

    assert detected["map_cells"] is compared["map_cells_t0"] is compared["map_cells_t1"] is None
