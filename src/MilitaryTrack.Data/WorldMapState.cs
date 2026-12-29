namespace MilitaryTrack.Data;

/// <summary>What is known about the world on one date: for every square, its newest photo until then.</summary>
public sealed record WorldMapState(
    IReadOnlyList<KnownSquare> Squares,
    IReadOnlyList<HighlightedArea> Areas,
    IReadOnlyList<KnownMovement> Movements,
    IReadOnlyDictionary<string, int> MilitaryByClass,
    int CivilianVehicles)
{
    public int MilitaryVehicles => Squares.Sum(s => s.Military);
    public double ObservedHa => Squares.Sum(s => s.ObservedHa);
    public DateOnly? Newest => Squares.Count == 0 ? null : Squares.Max(s => s.TakenOn);
    public DateOnly? Oldest => Squares.Count == 0 ? null : Squares.Min(s => s.TakenOn);
}

public sealed record KnownSquare(int X, int Y, DateOnly TakenOn, double ObservedHa, double ObservedRatio, int Military);

/// <summary>Neighbouring squares with many military vehicles. East is above 180 across the 180 degree meridian.</summary>
public sealed record HighlightedArea(
    string? Name,
    double West, double South, double East, double North,
    int Military,
    double DensityPerHa,
    DateOnly Newest,
    DateOnly Oldest,
    IReadOnlyList<AreaOnDate> History)
{
    public double Latitude => (South + North) / 2;
    public double Longitude => (West + East) / 2;
}

/// <param name="SeenRatio">Share of the area that the photos of this date show. Counts are comparable only if it is similar.</param>
public sealed record AreaOnDate(DateOnly TakenOn, int Military, double SeenRatio);

public sealed record KnownMovement(
    bool Arrived, string ClassName, double Latitude, double Longitude, DateOnly After, DateOnly Until);

public sealed record SavedAnalysis(
    int Id, string? Name, DateTime SavedAtUtc, double Latitude, double Longitude, IReadOnlyList<SavedPhoto> Photos,
    int Arrived, int Left)
{
    public bool IsComparison => Photos.Count > 1;
}

public sealed record SavedPhoto(DateOnly TakenOn, string FileName, int Military);
