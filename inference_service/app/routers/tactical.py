import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from .. import alignment, detection, tactical
from ..config import MAX_GSD_M_PER_PX, MIN_GSD_M_PER_PX, get_settings
from ..schemas import TacticalMapResponse
from .uploads import read_image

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

    # Before detection: refusing unrelated images takes a fraction of a second, inference does not.
    try:
        if upload_t0.geo and upload_t1.geo:
            aligned = alignment.align_by_coordinates(image_t0, upload_t0.geo, image_t1, upload_t1.geo)
        else:
            aligned = alignment.align(image_t0, image_t1)
    except alignment.AlignmentError as e:
        raise HTTPException(status_code=422, detail=str(e))

    gsd_t1 = gsd_m_per_px * aligned.scale
    try:  # both sizes first, so that no time is spent on T0 if T1 is too large
        detection.check_size(image_t0, gsd_m_per_px, settings)
        detection.check_size(image_t1, gsd_t1, settings)
    except detection.AreaTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))

    def find_vehicles(image, gsd):
        objects = detection.find_objects(
            image, gsd, model, settings.default_slice_size, settings.default_overlap_ratio, settings
        )
        return detection.extract_vehicle_points(detection.filter_by_confidence(objects, confidence_threshold))

    # Detection runs on the original images; only the vehicle positions are moved onto T0.
    all_t0 = find_vehicles(image_t0, gsd_m_per_px)
    all_t1 = aligned.to_t0(find_vehicles(image_t1, gsd_t1))
    points_t0 = aligned.inside_overlap(all_t0)
    points_t1 = aligned.inside_overlap(all_t1)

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
            "in the two images could not be matched more precisely."
        )
    ignored_t0, ignored_t1 = len(all_t0) - len(points_t0), len(all_t1) - len(points_t1)
    if ignored_t0 or ignored_t1:
        warnings.append(
            f"Vehicles outside the area visible in both images were not counted: {ignored_t0} in T0, {ignored_t1} in T1."
        )

    diff_matrix, bins_x, bins_y = tactical.calculate_tactical_heatmap(
        points_t0, points_t1, img_w, img_h, gsd_m_per_px, grid_size_m
    )
    covered = tactical.find_covered_sectors(
        aligned.overlap, img_w, img_h, bins_x, bins_y, grid_size_m / gsd_m_per_px
    )
    total_area_ha, density = tactical.calculate_density(len(points_t1), aligned.overlap_area_px, gsd_m_per_px)

    return TacticalMapResponse(
        image_width=img_w,
        image_height=img_h,
        bins_x=bins_x,
        bins_y=bins_y,
        # The change in a mostly unseen sector is unknown: null, not 0. A change that was
        # actually observed is always kept.
        diff_matrix=np.where(covered | (diff_matrix != 0), diff_matrix, None).tolist(),
        t0_coverage_ratio=min(aligned.overlap_area_px / (img_w * img_h), 1.0),
        alignment_method=aligned.method,
        alignment_points=aligned.agreeing_points,
        alignment_correction_m=aligned.correction_m,
        points_t0_count=len(points_t0),
        points_t1_count=len(points_t1),
        total_area_ha=total_area_ha,
        density_t1_veh_per_ha=density,
        gsd_m_per_px=gsd_m_per_px,
        grid_size_m=grid_size_m,
        location=upload_t0.location,
        confidence_threshold_applied=confidence_threshold,
        warnings=warnings,
    )
