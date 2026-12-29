using MilitaryTrack.Core.Dtos;

namespace MilitaryTrack.Data;

/// <summary>The result cannot be saved; the message is for the user.</summary>
public sealed class CannotSaveException(string message) : Exception(message);

public sealed record Photo(string FileName, DateOnly TakenOn);

/// <summary>Turns the answers of the inference service into something that can be saved.</summary>
public static class NewAnalysis
{
    public static Analysis FromDetection(DetectionResult result, Photo photo, string? name = null) => new()
    {
        Name = Clean(name),
        ConfidenceThreshold = result.ConfidenceThresholdApplied,
        Observations = [Observe(result.MapCells, result.Location, result.GsdMPerPx, photo, 0)],
    };

    public static Analysis FromComparison(TacticalMapResult result, Photo t0, Photo t1, string? name = null)
    {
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
                Observe(result.MapCellsT0, result.Location, result.GsdMPerPx, t0, 0),
                Observe(result.MapCellsT1, result.Location, result.GsdT1MPerPx, t1, 1),
            ],
            Movements = [.. result.Arrived.Select(v => Move(v, true)), .. result.Left.Select(v => Move(v, false))],
        };
    }

    private static string? Clean(string? name) => string.IsNullOrWhiteSpace(name) ? null : name.Trim();

    private static Observation Observe(List<MapCell>? cells, GeoLocation? location, double gsd, Photo photo, int position)
    {
        if (cells is null || location is null)
        {
            throw new CannotSaveException("The image has no coordinates, so it cannot be placed on the map. Use a GeoTIFF.");
        }

        return new Observation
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
    }

    private static Movement Move(MovedVehicle v, bool arrived) => new()
    {
        Arrived = arrived,
        ClassName = v.ClassName,
        Confidence = v.Confidence,
        Latitude = v.Latitude ?? throw new CannotSaveException("A moved vehicle has no position."),
        Longitude = v.Longitude ?? throw new CannotSaveException("A moved vehicle has no position."),
    };
}
