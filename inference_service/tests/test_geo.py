"""GeoTIFF reading, checked against positions and sizes that follow from the definitions of the
coordinate systems, not from another call to the same library."""

import base64
import io
import warnings
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning

from app import alignment, detection, geo

from conftest import fake_prediction, to_png
from scenes import make_scene

# UTM zone 16: easting 500,000 is the meridian 87 W and northing 0 the equator, where a map metre
# is 1/0.9996 real metres.
UTM_16N = "EPSG:26916"
UTM_ORIGIN = rasterio.Affine(0.3, 0, 500_000, 0, -0.3, 0)
NO_LIMIT = 10**9


def tiff_bytes(pixels, crs=UTM_16N, transform=UTM_ORIGIN, colors=None, **options):
    pixels = np.atleast_3d(pixels)
    h, w, count = pixels.shape
    with warnings.catch_warnings(), rasterio.MemoryFile() as memory:
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with memory.open(
            driver="GTiff", width=w, height=h, count=count, dtype=pixels.dtype, crs=crs, transform=transform, **options
        ) as target:
            target.write(pixels.transpose(2, 0, 1))
            if colors:
                target.colorinterp = colors
        return memory.read()


def read(data):
    return geo.read_tiff(io.BytesIO(data), NO_LIMIT)


def test_pixels_and_position_of_a_utm_file():
    scene = make_scene(width=300, height=200)

    image = read(tiff_bytes(scene, photometric="RGB"))

    assert (image.pixels == scene).all()
    assert image.warnings == []
    assert image.geo.gsd_m_per_px == pytest.approx(0.3 / 0.9996, rel=1e-4)
    np.testing.assert_allclose(image.geo.to_lon_lat(np.array([[0, 0]])), [[-87, 0]], atol=1e-6)
    # One degree of latitude is about 110.57 km at the equator.
    south = image.geo.to_lon_lat(np.array([[0, 200]]))[0, 1]
    assert south == pytest.approx(-200 * 0.3 / 0.9996 / 110_574, rel=1e-3)


def test_file_in_degrees_becomes_square_pixels_in_metres():
    # At 60 N, a degree of longitude is about half as long as a degree of latitude.
    step = 0.3 / 111_412  # 0.3 m of latitude there
    scene = make_scene(width=400, height=200)

    image = read(tiff_bytes(scene, crs="EPSG:4326", transform=rasterio.Affine(step, 0, 25, 0, -step, 60), photometric="RGB"))

    assert image.geo.gsd_m_per_px == pytest.approx(0.15, rel=0.01)
    assert image.pixels.shape[1] == 400
    assert image.pixels.shape[0] == pytest.approx(400, abs=3)
    h, w = image.pixels.shape[:2]
    np.testing.assert_allclose(image.geo.to_lon_lat(np.array([[w, h]])), [[25 + 400 * step, 60 - 200 * step]], atol=1e-9)


def test_web_map_metres_are_corrected_for_latitude():
    # Web Mercator stretches everything by 1/cos(latitude): 2x at 60 N.
    y_at_60_north = 6_378_137 * np.log(np.tan(np.pi / 4 + np.radians(60) / 2))
    transform = rasterio.Affine(0.6, 0, 0, 0, -0.6, y_at_60_north)

    image = read(tiff_bytes(make_scene(width=100, height=100), crs="EPSG:3857", transform=transform, photometric="RGB"))

    assert image.geo.gsd_m_per_px == pytest.approx(0.3, rel=0.01)


def test_16_bit_colors_are_stretched_without_the_empty_part():
    values = np.linspace(400, 2400, 100 * 100).reshape(100, 100).astype(np.uint16)
    values[:, :20] = 0  # no data
    values[50, 50] = 65_535  # one glaring roof

    image = read(tiff_bytes(np.dstack([values] * 3), photometric="RGB", nodata=0))

    seen = image.pixels[:, 20:]
    assert image.pixels.dtype == np.uint8
    assert (image.pixels[:, :20] == 0).all()
    assert seen.min() < 5 and seen.max() == 255
    assert np.median(seen) == pytest.approx(127, abs=10)
    assert "20% of the image has no data" in image.warnings[0]


def test_16_bit_version_of_a_photo_looks_like_the_8_bit_one():
    scene = make_scene()
    scene[..., 2] = scene[..., 2] // 2  # a yellowish photo must stay yellowish

    image = read(tiff_bytes(scene.astype(np.uint16) * 12 + 300, photometric="RGB"))

    assert np.abs(image.pixels.astype(int) - scene).mean() < 6


def test_red_green_and_blue_are_found_whatever_their_order():
    scene = make_scene(width=80, height=60)
    scene[..., 0] = 200
    infrared = np.full(scene.shape[:2], 9, dtype=np.uint8)
    names = [ColorInterp.blue, ColorInterp.green, ColorInterp.red, ColorInterp.undefined]

    named = read(tiff_bytes(np.dstack([scene[..., ::-1], infrared]), colors=names, photometric="MINISBLACK"))
    unnamed = read(tiff_bytes(np.dstack([scene] + [infrared] * 2), photometric="MINISBLACK"))
    gray = read(tiff_bytes(scene[..., 1]))

    assert (named.pixels == scene).all()
    assert (unnamed.pixels == scene).all() and "bands 1, 2 and 3" in unnamed.warnings[0]
    assert (gray.pixels == scene[..., [1, 1, 1]]).all()


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"crs": None, "transform": rasterio.Affine.identity()}, id="plain-tiff"),
        pytest.param({"crs": None}, id="no-coordinate-system"),
        pytest.param({"transform": rasterio.Affine(0.3, 0, 1e30, 0, -0.3, 1e30)}, id="impossible-position"),
    ],
)
def test_tiff_without_usable_coordinates_is_a_normal_image(options):
    scene = make_scene(width=80, height=60)

    image = read(tiff_bytes(scene, photometric="RGB", **options))

    assert (image.pixels == scene).all()
    assert image.geo is None
    assert "treated as a normal image" in image.warnings[0]


def test_too_many_pixels_are_refused_before_decoding():
    data = tiff_bytes(np.zeros((100, 100), dtype=np.uint16))

    with pytest.raises(geo.TooManyPixelsError):
        geo.read_tiff(io.BytesIO(data), max_pixels=19_999)
    geo.read_tiff(io.BytesIO(data), max_pixels=20_000)


def test_extremely_narrow_pixels_cannot_blow_up_the_image():
    # 200 x 200 px, but squaring pixels that are 100x taller than wide makes it 200 x 20,000.
    data = tiff_bytes(np.zeros((200, 200), np.uint8), crs="EPSG:4326", transform=rasterio.Affine(1e-7, 0, 0, 0, -1e-5, 0))

    with pytest.raises(geo.TooManyPixelsError):
        geo.read_tiff(io.BytesIO(data), max_pixels=1_000_000)


def test_file_that_reaches_beyond_the_pole_is_a_normal_image(client_without_model):
    # The center is a valid position; the top edge is at 90.02 N.
    transform = rasterio.Affine(0.458, 0, 0, 0, -0.0008, 90.02)
    data = tiff_bytes(make_scene(width=300, height=300), crs="EPSG:4326", transform=transform, photometric="RGB")

    response = client_without_model.post("/api/v1/preview", files={"file": ("a.tif", data)})

    assert response.status_code == 200
    assert response.json()["location"] is None


def test_bounds_across_the_180_degree_meridian(client_without_model):
    transform = rasterio.Affine(1e-5, 0, 179.999, 0, -1e-5, 0.001)
    data = tiff_bytes(make_scene(width=300, height=200), crs="EPSG:4326", transform=transform, photometric="RGB")

    west, _, east, _ = client_without_model.post(
        "/api/v1/preview", files={"file": ("a.tif", data)}
    ).json()["location"]["bounds"]

    assert (west, east) == (pytest.approx(179.999), pytest.approx(-179.998))


def test_16_bit_palette():
    indexes = np.array([[0, 300], [300, 0]], dtype=np.uint16)
    with rasterio.MemoryFile() as memory:
        with memory.open(
            driver="GTiff", width=2, height=2, count=1, dtype="uint16", crs=UTM_16N, transform=UTM_ORIGIN, photometric="PALETTE"
        ) as target:
            target.write(indexes, 1)
            target.write_colormap(1, {0: (1, 2, 3), 300: (200, 100, 50)})
        image = read(memory.read())

    assert image.pixels[0].tolist() == [[1, 2, 3], [200, 100, 50]]


def test_detect_uses_the_resolution_of_the_file_and_returns_positions(client_with_fake_model):
    data = tiff_bytes(make_scene(width=200, height=100), photometric="RGB")

    response = client_with_fake_model.post(
        "/api/v1/detect", files={"file": ("a.tif", data)}, data={"gsd_m_per_px": "0.15"}
    )

    body = response.json()
    assert body["gsd_m_per_px"] == pytest.approx(0.3, rel=1e-3)
    assert "not the given 0.15 m/px" in body["warnings"][0]
    first = body["detections"][0]  # the model saw [10, 10, 30, 30] at 0.15 m/px: 3 m east, 3 m south
    assert first["bbox"] == pytest.approx([5, 5, 15, 15], abs=0.05)
    assert first["latitude"] == pytest.approx(-3 / 110_574, rel=0.01)
    assert first["longitude"] == pytest.approx(-87 + 3 / 111_320, abs=1e-7)
    assert body["location"]["crs"] == UTM_16N
    west, south, east, north = body["location"]["bounds"]
    assert west < body["location"]["longitude"] < east and south < body["location"]["latitude"] < north


def test_tactical_map_takes_the_resolution_from_the_file(client_with_fake_model):
    scene = make_scene()
    data = tiff_bytes(scene, photometric="RGB")
    settings = {"grid_size_m": "30"}

    both = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.tif", data), "file_t1": ("b.tif", data)}, data=settings
    ).json()
    only_t1 = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.png", to_png(scene)), "file_t1": ("b.tif", data)}, data=settings
    ).json()

    assert both["total_area_ha"] == pytest.approx(180 * 180 / 10_000, rel=0.01)
    assert both["location"]["longitude"] == pytest.approx(-87 + 90 / 111_320, abs=1e-6)
    assert only_t1["location"] is None
    assert any("which would make T0 0.3 m/px instead of 0.15" in warning for warning in only_t1["warnings"])


def test_moved_vehicles_get_a_position(client_with_fake_model, monkeypatch):
    data = tiff_bytes(make_scene(), photometric="RGB")
    seen = [[fake_prediction("Large_Military_Vehicle", 0.9, [90, 190, 110, 210])], []]  # 15 m east, 30 m south
    found = iter(seen)
    monkeypatch.setattr(
        detection, "run_sliced_detection", lambda *args: SimpleNamespace(object_prediction_list=next(found))
    )

    body = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.tif", data), "file_t1": ("b.tif", data)}
    ).json()

    assert body["arrived"] == []
    assert body["left"][0]["longitude"] == pytest.approx(-87 + 15 / 111_320, abs=1e-7)
    assert body["left"][0]["latitude"] == pytest.approx(-30 / 0.9996 / 110_574, abs=1e-7)
    assert body["alignment_method"] == "coordinates_corrected"


def test_nothing_is_claimed_about_ground_without_data(client_with_fake_model, monkeypatch):
    # The left half of T1 has no data. A vehicle there at T0 is unknown, not gone.
    scene, clipped = make_scene(), make_scene()
    clipped[:, :300] = 0
    vehicles = [fake_prediction("Large_Military_Vehicle", 0.9, [x, 190, x + 20, 210]) for x in (200, 1000)]
    found = iter([vehicles, vehicles[1:]])
    monkeypatch.setattr(
        detection, "run_sliced_detection", lambda *args: SimpleNamespace(object_prediction_list=next(found))
    )

    body = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={
            "file_t0": ("a.tif", tiff_bytes(scene, photometric="RGB")),
            "file_t1": ("b.tif", tiff_bytes(clipped, photometric="RGB", nodata=0)),
        },
        data={"grid_size_m": "45"},
    ).json()

    assert body["left"] == body["arrived"] == []
    assert body["left_matrix"] == [[None] * 4] * 2 + [[0] * 4] * 2
    assert body["t0_coverage_ratio"] == pytest.approx(0.5, abs=0.01)
    assert body["total_area_ha"] == pytest.approx(180 * 90 / 10_000, rel=0.01)
    assert (body["points_t0_count"], body["points_t1_count"]) == (1, 1)


def test_black_pixels_in_the_shade_are_not_missing_data(client_with_fake_model):
    # nodata=0 also marks these. They must not stop the correction of a 3 m error in T1's coordinates.
    scene, speckled = make_scene(), make_scene()
    rng = np.random.default_rng(0)
    for x, y in rng.integers(0, 590, (60, 2)):
        speckled[y : y + 5, x : x + 5] = 0
    moved = rasterio.Affine(0.3, 0, 500_003, 0, -0.3, 0)

    data = tiff_bytes(speckled, transform=moved, photometric="RGB", nodata=0)
    body = client_with_fake_model.post(
        "/api/v1/tactical-map",
        files={"file_t0": ("a.tif", tiff_bytes(scene, photometric="RGB")), "file_t1": ("b.tif", data)},
    ).json()

    assert read(data).valid is None or read(data).valid.all()
    assert body["alignment_method"] == "coordinates_corrected"
    assert body["alignment_correction_m"] == pytest.approx(3, abs=0.4)


@pytest.mark.parametrize("t1_empty_px", [600, 270])
def test_too_little_shared_data_is_refused(client_with_fake_model, t1_empty_px):
    # T0 has data only on the left 55%, T1 nowhere or only on the right 55%: they share 10% of the image.
    t0, t1 = make_scene(), make_scene()
    t0[:, 330:] = 0
    t1[:, :t1_empty_px] = 0
    files = {
        "file_t0": ("a.tif", tiff_bytes(t0, photometric="RGB", nodata=0)),
        "file_t1": ("b.tif", tiff_bytes(t1, photometric="RGB", nodata=0)),
    }

    response = client_with_fake_model.post("/api/v1/tactical-map", files=files)

    assert (response.status_code, "too little ground" in response.json()["detail"]) == (422, True)


def test_uncorrected_coordinates_come_with_a_warning(client_with_fake_model):
    files = {
        "file_t0": ("a.tif", tiff_bytes(make_scene(), photometric="RGB")),
        "file_t1": ("b.tif", tiff_bytes(make_scene(seed=99), photometric="RGB")),
    }

    body = client_with_fake_model.post("/api/v1/tactical-map", files=files).json()

    assert body["alignment_method"] == "coordinates"
    assert any("by the coordinates in the files alone" in warning for warning in body["warnings"])


def test_too_large_a_pair_is_refused_before_the_slow_alignment(client_with_fake_model, monkeypatch):
    monkeypatch.setattr(alignment, "align_by_coordinates", lambda *args: pytest.fail("aligned first"))
    data = tiff_bytes(make_scene(), transform=rasterio.Affine(10, 0, 500_000, 0, -10, 0), photometric="RGB")

    response = client_with_fake_model.post(
        "/api/v1/tactical-map", files={"file_t0": ("a.tif", data), "file_t1": ("b.tif", data)}, data={"grid_size_m": "500"}
    )

    assert response.status_code == 413


def test_preview_works_without_a_model_and_shrinks_large_images(client_without_model):
    data = tiff_bytes(make_scene(width=3000, height=1500), photometric="RGB")

    body = client_without_model.post("/api/v1/preview", files={"file": ("a.tif", data)}).json()

    jpeg = cv2.imdecode(np.frombuffer(base64.b64decode(body["jpeg_base64"]), np.uint8), cv2.IMREAD_COLOR)
    assert jpeg.shape == (1000, 2000, 3)
    assert (body["image_width"], body["image_height"]) == (3000, 1500)
    assert body["gsd_m_per_px"] == pytest.approx(0.3, rel=1e-3)
    assert body["location"]["bounds"][0] == pytest.approx(-87)


def test_preview_of_an_image_without_coordinates(client_without_model):
    body = client_without_model.post("/api/v1/preview", files={"file": ("a.png", to_png(make_scene()))}).json()

    assert (body["gsd_m_per_px"], body["location"], body["warnings"]) == (None, None, [])


def test_damaged_tiff_and_unsupported_resolution_get_a_clear_answer(client_without_model):
    noise = np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8)
    data = tiff_bytes(noise, photometric="RGB")
    whole_country = tiff_bytes(noise, transform=rasterio.Affine(500, 0, 500_000, 0, -500, 4_000_000), photometric="RGB")

    for broken in (data[: len(data) // 2], data[:8], b"II*\0"):
        response = client_without_model.post("/api/v1/preview", files={"file": ("a.tif", broken)})
        assert (response.status_code, "damaged" in response.json()["detail"]) == (400, True)

    response = client_without_model.post("/api/v1/preview", files={"file": ("a.tif", whole_country)})
    assert (response.status_code, "0.01 to 100 m/px" in response.json()["detail"]) == (422, True)
