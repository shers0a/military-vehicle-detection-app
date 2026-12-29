namespace MilitaryTrack.Data;

/// <summary>What is known about the world on one date: for every square, its newest photo until then.</summary>
public sealed record WorldMapState(
    IReadOnlyList<KnownSquare> Squares,
    IReadOnlyList<HighlightedArea> Areas,
    IReadOnlyList<KnownMovement> Movements,
    IReadOnlyList<VehiclePosition> MilitaryPositions,
    IReadOnlyDictionary<string, int> MilitaryByClass,
    int CivilianVehicles)
{
    public int MilitaryVehicles => Squares.Sum(s => s.Military);
    public double ObservedHa => Squares.Sum(s => s.ObservedHa);
    public DateOnly? Newest => Squares.Count == 0 ? null : Squares.Max(s => s.TakenOn);
    public DateOnly? Oldest => Squares.Count == 0 ? null : Squares.Min(s => s.TakenOn);
}

public sealed record KnownSquare(int X, int Y, DateOnly TakenOn, double ObservedHa, double ObservedRatio, int Military)
{
    /// <summary>Military vehicles per hectare seen, but at least half of the square counts as seen: two vehicles on
    /// a thin strip at the edge of a photo would otherwise look like the densest place on Earth.</summary>
    public double DensityPerHa => Military / Math.Max(ObservedHa, WorldMapService.MostlySeen * WebMap.AreaHa(Y));
}

/// <summary>Neighbouring squares with many military vehicles.</summary>
/// <param name="Latitude">Middle of the densest square, like Longitude.</param>
/// <param name="PeakDensityPerHa">Military vehicles per hectare in the densest square. An average over the area
/// would hide a full yard next to ordinary ground.</param>
/// <param name="SquareCount">How many squares belong to the area.</param>
public sealed record HighlightedArea(
    string? Name, double Latitude, double Longitude, int Military, double PeakDensityPerHa, int SquareCount,
    DateOnly Newest, IReadOnlyList<AreaOnDate> History);

/// <summary>A military vehicle that is counted in one of the squares.</summary>
public readonly record struct VehiclePosition(double Latitude, double Longitude);

/// <param name="SeenRatio">Share of the area that the photos of this date show. Counts are comparable only if it is similar.</param>
public sealed record AreaOnDate(DateOnly TakenOn, int Military, double SeenRatio);

public sealed record KnownMovement(
    bool Arrived, string ClassName, double Latitude, double Longitude, DateOnly After, DateOnly Until);

public sealed record SavedAnalysis(
    int Id, string? Name, DateTime SavedAtUtc, double Latitude, double Longitude, IReadOnlyList<SavedPhoto> Photos,
    int Arrived, int Left, double ConfidenceThreshold)
{
    public bool IsComparison => Photos.Count > 1;
}

public sealed record SavedPhoto(DateOnly TakenOn, string FileName, int Military);
