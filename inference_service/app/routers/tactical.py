import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .. import alignment, detection, map_cells, tactical
from ..config import MAX_GSD_M_PER_PX, MIN_GSD_M_PER_PX, get_settings
from ..schemas import MovedVehicle, TacticalMapResponse
from .uploads import UploadedImage, read_image

router = APIRouter(tags=["tactical"])

MAX_GRID_SIZE_M = 100_000


# Plain `def` for the same reason as /detect: blocking inference must run in the thread pool.
@router.post("/tactical-map", response_model=TacticalMapResponse)
def tactical_map(
    request: Request,
    file_t0: UploadFile = File(...),
    file_t1: UploadFile = File(...),
    confidence_threshold: float | None = Form(None, ge=0, le=1),
    gsd_m_per_px: float | None = Form(None, ge=MIN_GSD_M_PER_PX, le=MAX_GSD_M_PER_PX),
    grid_size_m: float | None = Form(None, gt=0, le=MAX_GRID_SIZE_M),
):
    settings = get_settings()
    confidence_threshold = confidence_threshold if confidence_threshold is not None else settings.default_confidence_threshold
    grid_size_m = grid_size_m if grid_size_m is not None else settings.default_grid_size_m

    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail=request.app.state.model_error)

    upload_t0, upload_t1 = read_image(file_t0), read_image(file_t1)
    image_t0, image_t1 = upload_t0.pixels, upload_t1.pixels
    gsd_m_per_px, resolution_notes = upload_t0.choose_resolution(gsd_m_per_px, settings.default_gsd_m_per_px)

    # A sector smaller than one pixel would explode the number of grid cells.
    if grid_size_m < gsd_m_per_px:
        raise HTTPException(
            status_code=422,
            detail=f"grid_size_m ({grid_size_m:g}) must be at least one pixel wide (gsd_m_per_px = {gsd_m_per_px:.3g}).",
        )

    img_h, img_w = image_t0.shape[:2]
    bins_x, bins_y = tactical.calculate_grid_dimensions(img_w, img_h, gsd_m_per_px, grid_size_m)
    if bins_x * bins_y > tactical.MAX_SECTORS:
        raise HTTPException(
            status_code=422,
            detail=f"{grid_size_m:g} m sectors would split this image into {bins_x} x {bins_y} cells "
            f"(at most {tactical.MAX_SECTORS} in total). Use larger sectors.",
        )

    def check_size(image, gsd):
        try:
            detection.check_size(image, gsd, settings)
        except detection.AreaTooLargeError as e:
            raise HTTPException(status_code=413, detail=str(e))

    # Everything that can refuse the pair comes before detection, the cheapest first.
    check_size(image_t0, gsd_m_per_px)
    if upload_t1.geo:
        check_size(image_t1, upload_t1.geo.gsd_m_per_px)
    try:
        if upload_t0.geo and upload_t1.geo:
            aligned = alignment.align_by_coordinates(
                image_t0, upload_t0.geo, image_t1, upload_t1.geo, upload_t0.valid, upload_t1.valid
            )
        else:
            aligned = alignment.align(image_t0, image_t1)
        aligned = aligned.without_missing_data(image_t0, upload_t0.valid, image_t1, upload_t1.valid)
    except alignment.AlignmentError as e:
        raise HTTPException(status_code=422, detail=str(e))

    gsd_t1 = gsd_m_per_px * aligned.scale
    check_size(image_t1, gsd_t1)

    def find_objects(image, gsd):
        return detection.find_objects(
            image, gsd, model, settings.default_slice_size, settings.default_overlap_ratio, settings
        )

    # Detection runs on the original images; only the vehicle positions are moved onto T0.
    vehicles_t0 = tactical.place_on_t0(find_objects(image_t0, gsd_m_per_px))
    vehicles_t1 = tactical.place_on_t0(find_objects(image_t1, gsd_t1), aligned)

    # Matched before leaving out what only one image can see: at the border of the shared area, the
    # same vehicle can be just inside on one date and just outside on the other.
    left, arrived = tactical.match_vehicles(vehicles_t0, vehicles_t1, confidence_threshold)
    left = [v for v in left if aligned.in_overlap(v.x, v.y)]
    arrived = [v for v in arrived if aligned.in_overlap(v.x, v.y)]

    def split_by_overlap(vehicles):
        """The confident ones that both images could show, and how many military ones only one could."""
        confident = [v for v in vehicles if v.confidence >= confidence_threshold]
        shared = [v for v in confident if aligned.in_overlap(v.x, v.y)]
        return shared, count_military(confident) - count_military(shared)

    def count_military(vehicles):
        return sum(v.is_military for v in vehicles)

    shared_t0, ignored_t0 = split_by_overlap(vehicles_t0)
    shared_t1, ignored_t1 = split_by_overlap(vehicles_t1)
    count_t0, count_t1 = count_military(shared_t0), count_military(shared_t1)

    cells_t0 = cells_t1 = None
    if upload_t0.geo:
        seen = aligned.shared_pixels(img_w, img_h)
        cells_t0, cells_t1 = (
            map_cells.describe(upload_t0.geo, img_w, img_h, vehicles, seen) for vehicles in (shared_t0, shared_t1)
        )

    coarse = [
        detection.coarse_image_warning(gsd_m_per_px, settings, "T0"),
        detection.coarse_image_warning(gsd_t1, settings, "T1"),
    ]
    warnings = [f"T0: {note}" for note in upload_t0.warnings] + [f"T1: {note}" for note in upload_t1.warnings]
    warnings += resolution_notes + [warning for warning in coarse if warning]
    if upload_t0.geo is None and upload_t1.geo and abs(gsd_t1 / upload_t1.geo.gsd_m_per_px - 1) > 0.05:
        warnings.append(
            f"The T1 file says {upload_t1.geo.gsd_m_per_px:.3g} m/px, which would make T0 "
            f"{upload_t1.geo.gsd_m_per_px / aligned.scale:.3g} m/px instead of {gsd_m_per_px:g}. Check the resolution."
        )
    if aligned.method == "coordinates":
        warnings.append(
            "T1 was placed by the coordinates in the files alone, which can be a few metres off: the ground "
            "in the two images could not be matched more precisely. Parked vehicles may be reported as moved."
        )
    if ignored_t0 or ignored_t1:
        warnings.append(
            f"Vehicles outside the area visible in both images were not counted: {ignored_t0} in T0, {ignored_t1} in T1."
        )

    counts_arrived = tactical.count_per_sector(arrived, img_w, img_h, gsd_m_per_px, grid_size_m)
    counts_left = tactical.count_per_sector(left, img_w, img_h, gsd_m_per_px, grid_size_m)
    covered = tactical.find_covered_sectors(
        aligned.overlap, img_w, img_h, bins_x, bins_y, grid_size_m / gsd_m_per_px, aligned.shared
    )
    # The change in a mostly unseen sector is unknown: null, not 0. A change that was actually
    # observed is always kept.
    known = covered | (counts_arrived > 0) | (counts_left > 0)
    area_t0_px = img_w * img_h if upload_t0.valid is None else np.count_nonzero(upload_t0.valid)
    total_area_ha, density = tactical.calculate_density(count_t1, aligned.overlap_area_px, gsd_m_per_px)

    return TacticalMapResponse(
        image_width=img_w,
        image_height=img_h,
        bins_x=bins_x,
        bins_y=bins_y,
        arrived_matrix=np.where(known, counts_arrived, None).tolist(),
        left_matrix=np.where(known, counts_left, None).tolist(),
        arrived=_describe(arrived, upload_t0),
        left=_describe(left, upload_t0),
        t0_coverage_ratio=min(aligned.overlap_area_px / area_t0_px, 1.0),
        alignment_method=aligned.method,
        alignment_points=aligned.agreeing_points,
        alignment_correction_m=aligned.correction_m,
        points_t0_count=count_t0,
        points_t1_count=count_t1,
        total_area_ha=total_area_ha,
        density_t1_veh_per_ha=density,
        gsd_m_per_px=gsd_m_per_px,
        gsd_t1_m_per_px=gsd_t1,
        grid_size_m=grid_size_m,
        location=upload_t0.location,
        map_cells_t0=cells_t0,
        map_cells_t1=cells_t1,
        confidence_threshold_applied=confidence_threshold,
        warnings=warnings,
    )


def _describe(vehicles: list[tactical.Vehicle], upload_t0: UploadedImage) -> list[MovedVehicle]:
    moved = [MovedVehicle(class_name=v.class_name, confidence=v.confidence, x=v.x, y=v.y) for v in vehicles]
    if upload_t0.geo:
        positions = upload_t0.geo.to_lon_lat(np.array([(v.x, v.y) for v in vehicles]))
        for item, (longitude, latitude) in zip(moved, positions):
            item.longitude, item.latitude = longitude, latitude
    return moved
