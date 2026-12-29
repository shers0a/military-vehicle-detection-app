using System.Text.Json.Serialization;

namespace MilitaryTrack.Core.Dtos;

/// <summary>What one image shows of one fixed square of the world map.</summary>
public sealed class MapCell
{
    /// <summary>Web map tile at zoom 18, counted eastwards from 180 W.</summary>
    [JsonPropertyName("x")]
    public int X { get; set; }

    /// <summary>Counted southwards from 85 N.</summary>
    [JsonPropertyName("y")]
    public int Y { get; set; }

    /// <summary>Ground seen, without empty parts of the image.</summary>
    [JsonPropertyName("observed_ha")]
    public double ObservedHa { get; set; }

    /// <summary>Share of the square that was seen, 0-1.</summary>
    [JsonPropertyName("observed_ratio")]
    public double ObservedRatio { get; set; }

    /// <summary>At or above the confidence threshold, civilian ones too.</summary>
    [JsonPropertyName("vehicles")]
    public List<MapVehicle> Vehicles { get; set; } = [];
}

public sealed class MapVehicle
{
    [JsonPropertyName("class_name")]
    public string ClassName { get; set; } = "";

    [JsonPropertyName("confidence")]
    public double Confidence { get; set; }

    [JsonPropertyName("is_military")]
    public bool IsMilitary { get; set; }

    [JsonPropertyName("latitude")]
    public double Latitude { get; set; }

    [JsonPropertyName("longitude")]
    public double Longitude { get; set; }
}
