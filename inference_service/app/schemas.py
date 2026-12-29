from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str | None = None
    model_path: str | None = None
    detail: str | None = None


class ConfigResponse(BaseModel):
    class_names: list[str]
    default_confidence_threshold: float
    default_slice_size: int
    default_overlap_ratio: float
    default_gsd_m_per_px: float
    default_grid_size_m: float


class GeoLocation(BaseModel):
    """Where an image lies on Earth, in WGS84 degrees."""

    latitude: float = Field(description="Of the image center")
    longitude: float = Field(description="Of the image center")
    bounds: list[float] = Field(description="[west, south, east, north]; west > east if it crosses the 180 degree meridian")
    crs: str = Field(description="Coordinate system of the file, e.g. EPSG:26916")


class PreviewResponse(BaseModel):
    image_width: int
    image_height: int
    gsd_m_per_px: float | None = Field(description="From the file; null if it does not say")
    location: GeoLocation | None = None
    jpeg_base64: str = Field(description="The image as JPEG, at most 2000 px wide or tall")
    warnings: list[str] = []


class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: list[float] = Field(description="[x_min, y_min, x_max, y_max] in original image pixels")
    latitude: float | None = Field(None, description="Of the box center; null if the file has no coordinates")
    longitude: float | None = None


class MapVehicle(BaseModel):
    class_name: str
    confidence: float
    is_military: bool
    latitude: float
    longitude: float


class MapCell(BaseModel):
    """What one image shows of one fixed square of the world map."""

    x: int = Field(description="Web map tile at zoom 18, counted eastwards from 180 W")
    y: int = Field(description="Web map tile at zoom 18, counted southwards from 85 N")
    observed_ha: float = Field(description="Ground seen, without empty parts of the image")
    observed_ratio: float = Field(description="Share of the square that was seen, 0-1")
    vehicles: list[MapVehicle] = Field(description="At or above the confidence threshold, civilian ones too")


class DetectResponse(BaseModel):
    image_width: int
    image_height: int
    total_objects: int
    counts: dict[str, int]
    detections: list[Detection]
    model_device: str
    confidence_threshold_applied: float
    gsd_m_per_px: float
    location: GeoLocation | None = None
    map_cells: list[MapCell] | None = Field(None, description="Null if the file has no coordinates")
    warnings: list[str] = []


class MovedVehicle(BaseModel):
    class_name: str
    confidence: float
    x: float = Field(description="Center, in T0 pixels")
    y: float = Field(description="Center, in T0 pixels")
    latitude: float | None = Field(None, description="Null if T0 has no coordinates")
    longitude: float | None = None


class TacticalMapResponse(BaseModel):
    image_width: int
    image_height: int
    bins_x: int
    bins_y: int
    arrived_matrix: list[list[int | None]] = Field(
        description="[x][y] = vehicles that arrived, per sector of T0; null where T1 covers less than half of the sector"
    )
    left_matrix: list[list[int | None]] = Field(description="[x][y] = vehicles that left, like arrived_matrix")
    arrived: list[MovedVehicle] = Field(description="Seen at T1, with nothing at that spot at T0")
    left: list[MovedVehicle] = Field(description="Seen at T0, with nothing at that spot at T1")
    t0_coverage_ratio: float = Field(description="Share of T0 that T1 also covers, 0-1")
    alignment_method: str = Field(
        description="features: matching points; coordinates: from the files; "
        "coordinates_corrected: from the files, then corrected by comparing the ground"
    )
    alignment_points: int = Field(description="Matching points that agree on how T1 lies over T0 (features only)")
    alignment_correction_m: float = Field(description="How far the coordinates of T1 were moved")
    points_t0_count: int
    points_t1_count: int
    total_area_ha: float
    density_t1_veh_per_ha: float
    gsd_m_per_px: float = Field(description="Resolution of T0")
    gsd_t1_m_per_px: float = Field(description="Resolution of T1, which follows from the alignment")
    grid_size_m: float
    location: GeoLocation | None = Field(None, description="Of T0")
    map_cells_t0: list[MapCell] | None = Field(
        None, description="Only the ground that both images show; null if T0 has no coordinates"
    )
    map_cells_t1: list[MapCell] | None = Field(None, description="Like map_cells_t0, for the same ground at T1")
    confidence_threshold_applied: float
    warnings: list[str] = []
