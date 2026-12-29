using System.Text.Json.Serialization;

namespace MilitaryTrack.Core.Dtos;

public sealed class TacticalMapOptions
{
    public double? ConfidenceThreshold { get; set; }
    public double? GsdMPerPx { get; set; }
    public double? GridSizeM { get; set; }
}

public sealed class MovedVehicle
{
    [JsonPropertyName("class_name")]
    public string ClassName { get; set; } = "";

    [JsonPropertyName("confidence")]
    public double Confidence { get; set; }

    /// <summary>Center, in T0 pixels.</summary>
    [JsonPropertyName("x")]
    public double X { get; set; }

    [JsonPropertyName("y")]
    public double Y { get; set; }

    /// <summary>Null if T0 has no coordinates.</summary>
    [JsonPropertyName("latitude")]
    public double? Latitude { get; set; }

    [JsonPropertyName("longitude")]
    public double? Longitude { get; set; }
}

public sealed class TacticalMapResult
{
    [JsonPropertyName("image_width")]
    public int ImageWidth { get; set; }

    [JsonPropertyName("image_height")]
    public int ImageHeight { get; set; }

    [JsonPropertyName("bins_x")]
    public int BinsX { get; set; }

    [JsonPropertyName("bins_y")]
    public int BinsY { get; set; }

    /// <summary>arrived_matrix[x][y] = vehicles that arrived in that grid cell, or null where
    /// T1 covers less than half of the cell, so the change is unknown.</summary>
    [JsonPropertyName("arrived_matrix")]
    public int?[][] ArrivedMatrix { get; set; } = [];

    [JsonPropertyName("left_matrix")]
    public int?[][] LeftMatrix { get; set; } = [];

    [JsonPropertyName("arrived")]
    public List<MovedVehicle> Arrived { get; set; } = [];

    [JsonPropertyName("left")]
    public List<MovedVehicle> Left { get; set; } = [];

    /// <summary>Share of T0 that T1 also covers, 0-1.</summary>
    [JsonPropertyName("t0_coverage_ratio")]
    public double T0CoverageRatio { get; set; }

    /// <summary>"features", "coordinates" (from the files) or "coordinates_corrected".</summary>
    [JsonPropertyName("alignment_method")]
    public string AlignmentMethod { get; set; } = "";

    /// <summary>How far the coordinates of T1 were moved, in metres.</summary>
    [JsonPropertyName("alignment_correction_m")]
    public double AlignmentCorrectionM { get; set; }

    /// <summary>Matching points that agree on how T1 lies over T0; more means a safer alignment.
    /// Only for the "features" method.</summary>
    [JsonPropertyName("alignment_points")]
    public int AlignmentPoints { get; set; }

    [JsonPropertyName("points_t0_count")]
    public int PointsT0Count { get; set; }

    [JsonPropertyName("points_t1_count")]
    public int PointsT1Count { get; set; }

    [JsonPropertyName("total_area_ha")]
    public double TotalAreaHa { get; set; }

    [JsonPropertyName("density_t1_veh_per_ha")]
    public double DensityT1VehPerHa { get; set; }

    /// <summary>Of T0.</summary>
    [JsonPropertyName("gsd_m_per_px")]
    public double GsdMPerPx { get; set; }

    [JsonPropertyName("gsd_t1_m_per_px")]
    public double GsdT1MPerPx { get; set; }

    [JsonPropertyName("grid_size_m")]
    public double GridSizeM { get; set; }

    /// <summary>Of T0; null if its file has no coordinates.</summary>
    [JsonPropertyName("location")]
    public GeoLocation? Location { get; set; }

    /// <summary>Only the ground that both images show; null if T0 has no coordinates.</summary>
    [JsonPropertyName("map_cells_t0")]
    public List<MapCell>? MapCellsT0 { get; set; }

    [JsonPropertyName("map_cells_t1")]
    public List<MapCell>? MapCellsT1 { get; set; }

    [JsonPropertyName("confidence_threshold_applied")]
    public double ConfidenceThresholdApplied { get; set; }

    [JsonPropertyName("warnings")]
    public List<string> Warnings { get; set; } = [];
}
