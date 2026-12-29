using MilitaryTrack.Core.Dtos;

namespace MilitaryTrack.Data;

/// <summary>The result cannot be saved; the message is for the user.</summary>
public sealed class CannotSaveException(string message) : Exception(message);

public sealed record Photo(string FileName, DateOnly TakenOn);

/// <summary>Turns the answers of the inference service into something that can be saved.</summary>
public static class NewAnalysis
{
    /// <summary>The model misses most vehicles in coarser photos (the inference service warns from the same value).
    /// On the map, such a photo would replace a good count of the same place with one that is far too low.</summary>
    public const double CoarsestGsdMPerPx = 0.35;

    /// <summary>Why this result cannot be saved, or null if it can.</summary>
    public static string? WhyNot(DetectionResult result) => WhyNot("This image", result.MapCells, result.Location, result.GsdMPerPx);

    /// <inheritdoc cref="WhyNot(DetectionResult)"/>
    public static string? WhyNot(TacticalMapResult result) =>
        WhyNot("T0", result.MapCellsT0, result.Location, result.GsdMPerPx)
        ?? WhyNot("T1", result.MapCellsT1, result.Location, result.GsdT1MPerPx);

    private static string? WhyNot(string image, List<MapCell>? cells, GeoLocation? location, double gsd)
    {
        if (cells is null || location is null)
        {
            return $"{image} has no coordinates, so this result cannot be placed on the world map. Use a GeoTIFF.";
        }

        if (cells.Count == 0)
        {
            return $"{image} shows no ground that can be placed on the world map: it is empty, or too close to a pole.";
        }

        return gsd > CoarsestGsdMPerPx * 1.01 // a file of exactly this resolution measures slightly more or less on the ground
            ? string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"{image} is too coarse for the world map ({gsd:0.##} m/px, it needs {CoarsestGsdMPerPx} or finer): most vehicles are probably missed, and it could replace a better count of the same place.")
            : null;
    }

    public static Analysis FromDetection(DetectionResult result, Photo photo, string? name = null)
    {
        Require(WhyNot(result));
        return new Analysis
        {
            Name = Clean(name),
            ConfidenceThreshold = result.ConfidenceThresholdApplied,
            Observations = [Observe(result.MapCells!, result.Location!, result.GsdMPerPx, photo, 0)],
        };
    }

    public static Analysis FromComparison(TacticalMapResult result, Photo t0, Photo t1, string? name = null)
    {
        Require(WhyNot(result));
        if (t1.TakenOn < t0.TakenOn)
        {
            throw new CannotSaveException("T1 must not be older than T0: arrivals and departures would be swapped.");
        }

        return new Analysis
        {
            Name = Clean(name),
            ConfidenceThreshold = result.ConfidenceThresholdApplied,
            Observations =
            [
                Observe(result.MapCellsT0!, result.Location!, result.GsdMPerPx, t0, 0),
                Observe(result.MapCellsT1!, result.Location!, result.GsdT1MPerPx, t1, 1),
            ],
            Movements = [.. result.Arrived.Select(v => Move(v, true)), .. result.Left.Select(v => Move(v, false))],
        };
    }

    private static string? Clean(string? name) => string.IsNullOrWhiteSpace(name) ? null : name.Trim();

    private static void Require(string? problem)
    {
        if (problem is not null)
        {
            throw new CannotSaveException(problem);
        }
    }

    private static Observation Observe(List<MapCell> cells, GeoLocation location, double gsd, Photo photo, int position) =>
        new()
        {
            Position = position,
            TakenOn = photo.TakenOn,
            FileName = photo.FileName,
            GsdMPerPx = gsd,
            Latitude = location.Latitude,
            Longitude = location.Longitude,
            Squares =
            [
                .. cells.Select(c => new ObservedSquare
                {
                    X = c.X,
                    Y = c.Y,
                    ObservedHa = c.ObservedHa,
                    ObservedRatio = c.ObservedRatio,
                    Vehicles =
                    [
                        .. c.Vehicles.Select(v => new ObservedVehicle
                        {
                            ClassName = v.ClassName,
                            Confidence = v.Confidence,
                            IsMilitary = v.IsMilitary,
                            Latitude = v.Latitude,
                            Longitude = v.Longitude,
                        }),
                    ],
                }),
            ],
        };

    private static Movement Move(MovedVehicle v, bool arrived) => new()
    {
        Arrived = arrived,
        ClassName = v.ClassName,
        Confidence = v.Confidence,
        Latitude = v.Latitude ?? throw new CannotSaveException("A moved vehicle has no position."),
        Longitude = v.Longitude ?? throw new CannotSaveException("A moved vehicle has no position."),
    };
}
