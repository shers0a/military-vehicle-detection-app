using Microsoft.EntityFrameworkCore;

namespace MilitaryTrack.Data;

/// <summary>Saves analyses and combines them into one map.</summary>
public sealed class WorldMapService(IDbContextFactory<MapDbContext> databases, TimeProvider clock)
{
    /// <summary>Forest and other ground without vehicles reached at most 4 false ones per square on real photos.</summary>
    public const int MinVehiclesToHighlight = 5;

    /// <summary>A photo that shows less of a square does not replace an older one that shows more.</summary>
    internal const double MostlySeen = 0.5;

    public async Task<int> SaveAsync(Analysis analysis, CancellationToken ct = default)
    {
        // The same "today" as on the pages. A later photo would be saved but not shown.
        var latest = DateOnly.FromDateTime(clock.GetLocalNow().DateTime);
        foreach (var photo in analysis.Observations)
        {
            if (photo.TakenOn > latest || photo.TakenOn.Year < 1900)
            {
                throw new CannotSaveException($"{photo.TakenOn:yyyy-MM-dd} cannot be the date of a photo.");
            }
        }

        analysis.SavedAtUtc = clock.GetUtcNow().UtcDateTime;
        await using var db = await databases.CreateDbContextAsync(ct);
        db.Add(analysis);
        await db.SaveChangesAsync(ct);
        return analysis.Id;
    }

    /// <summary>Newest first.</summary>
    public async Task<IReadOnlyList<SavedAnalysis>> ListAsync(CancellationToken ct = default)
    {
        await using var db = await databases.CreateDbContextAsync(ct);
        var rows = await db.Analyses
            .OrderByDescending(a => a.Id)
            .Select(a => new
            {
                a.Id,
                a.Name,
                a.SavedAtUtc,
                a.ConfidenceThreshold,
                Photos = a.Observations.OrderBy(o => o.Position).Select(o => new
                {
                    o.TakenOn,
                    o.FileName,
                    o.Latitude,
                    o.Longitude,
                    Military = o.Squares.Sum(s => s.Vehicles.Count(v => v.IsMilitary)),
                }).ToList(),
                Arrived = a.Movements.Count(m => m.Arrived),
                Left = a.Movements.Count(m => !m.Arrived),
            })
            .ToListAsync(ct);

        return
        [
            .. rows.Select(a => new SavedAnalysis(
                a.Id, a.Name, DateTime.SpecifyKind(a.SavedAtUtc, DateTimeKind.Utc), a.Photos[0].Latitude, a.Photos[0].Longitude,
                [.. a.Photos.Select(p => new SavedPhoto(p.TakenOn, p.FileName, p.Military))], a.Arrived, a.Left, a.ConfidenceThreshold)),
        ];
    }

    /// <summary>False if it was already gone.</summary>
    public async Task<bool> DeleteAsync(int id, CancellationToken ct = default)
    {
        await using var db = await databases.CreateDbContextAsync(ct);
        return await db.Analyses.Where(a => a.Id == id).ExecuteDeleteAsync(ct) > 0; // the rest goes with it (cascade)
    }

    public async Task<WorldMapState> GetStateAsync(DateOnly asOf, CancellationToken ct = default)
    {
        await using var db = await databases.CreateDbContextAsync(ct);
        var seen = await db.Squares
            .Where(s => s.Observation.TakenOn <= asOf)
            .Select(s => new Seen(
                s.Id, s.X, s.Y, s.ObservedHa, s.ObservedRatio, s.Observation.TakenOn, s.Observation.Position,
                s.Observation.AnalysisId, s.Observation.Analysis.Name))
            .ToListAsync(ct);
        var vehicles = (await db.Vehicles
                .GroupBy(v => new { v.ObservedSquareId, v.ClassName, v.IsMilitary })
                .Select(g => new { g.Key.ObservedSquareId, g.Key.ClassName, g.Key.IsMilitary, Count = g.Count() })
                .ToListAsync(ct))
            .ToLookup(v => v.ObservedSquareId);
        int Military(Seen s) => vehicles[s.Id].Where(v => v.IsMilitary).Sum(v => v.Count);

        var bySquare = seen.GroupBy(s => (s.X, s.Y)).ToDictionary(g => g.Key, g => g.ToList());
        var current = bySquare.ToDictionary(g => g.Key, g => Best(g.Value));
        var inSight = current.Values.SelectMany(s => vehicles[s.Id]).ToList();

        var shown = current.Values.Select(s => s.Id).ToHashSet();
        var positions = (await db.Squares
                .Where(s => s.Observation.TakenOn <= asOf)
                .SelectMany(s => s.Vehicles.Where(v => v.IsMilitary), (s, v) => new { SquareId = s.Id, v.Latitude, v.Longitude })
                .ToListAsync(ct))
            .Where(v => shown.Contains(v.SquareId))
            .Select(v => new VehiclePosition(v.Latitude, v.Longitude));

        return new WorldMapState(
            [.. current.Values.Select(s => ToKnown(s, Military))],
            FindAreas(current, bySquare, Military),
            await FindMovementsAsync(db, current, bySquare, ct),
            [.. positions],
            inSight.Where(v => v.IsMilitary).GroupBy(v => v.ClassName).ToDictionary(g => g.Key, g => g.Sum(v => v.Count)),
            inSight.Where(v => !v.IsMilitary).Sum(v => v.Count));
    }

    private sealed record Seen(
        int Id, int X, int Y, double ObservedHa, double ObservedRatio, DateOnly TakenOn, int Position, int AnalysisId, string? Name);

    private static KnownSquare ToKnown(Seen s, Func<Seen, int> military) =>
        new(s.X, s.Y, s.TakenOn, s.ObservedHa, s.ObservedRatio, military(s));

    /// <summary>The newest one that shows most of the square, otherwise the one that shows the most of it.</summary>
    private static Seen Best(IEnumerable<Seen> sameSquare)
    {
        var newestFirst = sameSquare
            .OrderByDescending(s => s.TakenOn).ThenByDescending(s => s.ObservedRatio).ThenByDescending(s => s.Id).ToList();
        return newestFirst.Find(s => s.ObservedRatio >= MostlySeen) ?? newestFirst.MaxBy(s => s.ObservedRatio)!;
    }

    private static List<HighlightedArea> FindAreas(
        Dictionary<(int X, int Y), Seen> current, Dictionary<(int X, int Y), List<Seen>> bySquare, Func<Seen, int> military)
    {
        var left = current.Where(s => military(s.Value) >= MinVehiclesToHighlight).Select(s => s.Key).ToHashSet();
        var areas = new List<HighlightedArea>();
        while (left.Count > 0)
        {
            // Collects everything that touches the first square, corners included.
            var first = left.First();
            left.Remove(first);
            List<(int X, int Y)> squares = [first];
            for (var i = 0; i < squares.Count; i++)
            {
                for (var dx = -1; dx <= 1; dx++)
                {
                    for (var dy = -1; dy <= 1; dy++)
                    {
                        var neighbour = (WebMap.Wrap(squares[i].X + dx), squares[i].Y + dy);
                        if (left.Remove(neighbour))
                        {
                            squares.Add(neighbour);
                        }
                    }
                }
            }

            areas.Add(Describe(squares, current, bySquare, military));
        }

        return [.. areas.OrderByDescending(a => a.PeakDensityPerHa).ThenByDescending(a => a.Military)];
    }

    private static HighlightedArea Describe(
        List<(int X, int Y)> squares, Dictionary<(int X, int Y), Seen> current, Dictionary<(int X, int Y), List<Seen>> bySquare,
        Func<Seen, int> military)
    {
        var known = squares.Select(s => current[s]).ToList();
        var densest = known.Select(s => ToKnown(s, military)).MaxBy(s => s.DensityPerHa)!;

        var history = squares
            .SelectMany(s => bySquare[s].GroupBy(seen => seen.TakenOn).Select(day => Best(day)))
            .GroupBy(s => s.TakenOn)
            .OrderBy(day => day.Key)
            .Select(day => new AreaOnDate(day.Key, day.Sum(military), day.Sum(s => s.ObservedRatio) / squares.Count))
            .ToList();

        return new HighlightedArea(
            known.Where(s => s.Name is not null).MaxBy(s => s.TakenOn)?.Name,
            (WebMap.North(densest.Y) + WebMap.North(densest.Y + 1)) / 2, (WebMap.West(densest.X) + WebMap.West(densest.X + 1)) / 2,
            known.Sum(military), densest.DensityPerHa, squares.Count, known.Max(s => s.TakenOn), history);
    }

    /// <summary>Only the movement that led to what the map shows now: older comparisons of a square are
    /// replaced together with its vehicles, and a repeated one is not counted twice.</summary>
    private static async Task<List<KnownMovement>> FindMovementsAsync(
        MapDbContext db, Dictionary<(int X, int Y), Seen> current, Dictionary<(int X, int Y), List<Seen>> bySquare, CancellationToken ct)
    {
        var latestComparison = current.ToDictionary(
            s => s.Key,
            s => bySquare[s.Key].Where(o => o.Position == 1 && o.TakenOn == s.Value.TakenOn).ToList() is { Count: > 0 } sameDay
                ? Best(sameDay).AnalysisId : 0);
        var used = latestComparison.Values.Distinct().ToList();

        var moved = await db.Movements
            .Where(m => used.Contains(m.AnalysisId))
            .Select(m => new
            {
                m.AnalysisId,
                m.Arrived,
                m.ClassName,
                m.Latitude,
                m.Longitude,
                After = m.Analysis.Observations.Where(o => o.Position == 0).Select(o => o.TakenOn).First(),
                Until = m.Analysis.Observations.Where(o => o.Position == 1).Select(o => o.TakenOn).First(),
            })
            .ToListAsync(ct);

        return
        [
            .. moved
                .Where(m => latestComparison.GetValueOrDefault(WebMap.SquareAt(m.Latitude, m.Longitude)) == m.AnalysisId)
                .Select(m => new KnownMovement(m.Arrived, m.ClassName, m.Latitude, m.Longitude, m.After, m.Until)),
        ];
    }
}
