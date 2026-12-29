using System.Text.Json.Serialization;

namespace MilitaryTrack.Core.Dtos;

/// <summary>Where an image lies on Earth, in WGS84 degrees.</summary>
public sealed class GeoLocation
{
    [JsonPropertyName("latitude")]
    public double Latitude { get; set; }

    [JsonPropertyName("longitude")]
    public double Longitude { get; set; }

    /// <summary>[west, south, east, north]</summary>
    [JsonPropertyName("bounds")]
    public double[] Bounds { get; set; } = [];

    [JsonPropertyName("crs")]
    public string Crs { get; set; } = "";
}

public sealed class ImagePreview
{
    [JsonPropertyName("image_width")]
    public int ImageWidth { get; set; }

    [JsonPropertyName("image_height")]
    public int ImageHeight { get; set; }

    /// <summary>Resolution stated by the file, or null if it does not say.</summary>
    [JsonPropertyName("gsd_m_per_px")]
    public double? GsdMPerPx { get; set; }

    [JsonPropertyName("location")]
    public GeoLocation? Location { get; set; }

    [JsonPropertyName("jpeg_base64")]
    public string JpegBase64 { get; set; } = "";

    [JsonPropertyName("warnings")]
    public List<string> Warnings { get; set; } = [];
}
