namespace MilitaryTrack.Data;

/// <summary>One saved result: a detection (one observation) or a comparison (two).</summary>
public sealed class Analysis
{
    public int Id { get; set; }
    public string? Name { get; set; }
    public DateTime SavedAtUtc { get; set; }
    public double ConfidenceThreshold { get; set; }
    public List<Observation> Observations { get; set; } = [];
    public List<Movement> Movements { get; set; } = [];
}

/// <summary>What one photo showed.</summary>
public sealed class Observation
{
    public int Id { get; set; }
    public int AnalysisId { get; set; }
    public Analysis Analysis { get; set; } = null!;

    /// <summary>0 for T0 or a single image, 1 for T1.</summary>
    public int Position { get; set; }

    public DateOnly TakenOn { get; set; }
    public string FileName { get; set; } = "";
    public double GsdMPerPx { get; set; }
    public double Latitude { get; set; }
    public double Longitude { get; set; }
    public List<ObservedSquare> Squares { get; set; } = [];
}

/// <summary>One square of the world map (see <see cref="WebMap"/>) as one photo showed it.</summary>
public sealed class ObservedSquare
{
    public int Id { get; set; }
    public int ObservationId { get; set; }
    public Observation Observation { get; set; } = null!;
    public int X { get; set; }
    public int Y { get; set; }
    public double ObservedHa { get; set; }
    public double ObservedRatio { get; set; }
    public List<ObservedVehicle> Vehicles { get; set; } = [];
}

public sealed class ObservedVehicle
{
    public int Id { get; set; }
    public int ObservedSquareId { get; set; }
    public string ClassName { get; set; } = "";
    public double Confidence { get; set; }
    public bool IsMilitary { get; set; }
    public double Latitude { get; set; }
    public double Longitude { get; set; }
}

/// <summary>A vehicle that arrived or left between the two photos of a comparison.</summary>
public sealed class Movement
{
    public int Id { get; set; }
    public int AnalysisId { get; set; }
    public Analysis Analysis { get; set; } = null!;
    public bool Arrived { get; set; }
    public string ClassName { get; set; } = "";
    public double Confidence { get; set; }
    public double Latitude { get; set; }
    public double Longitude { get; set; }
}
