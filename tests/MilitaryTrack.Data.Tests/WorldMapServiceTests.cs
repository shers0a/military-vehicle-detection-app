using MilitaryTrack.Core.Dtos;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;

namespace MilitaryTrack.Data.Tests;

/// <summary>Runs on a real SQLite file, prepared like the app does it.</summary>
public sealed class WorldMapServiceTests : IDisposable
{
    private const int X = 68465, Y = 104857; // near Anniston
    private static readonly DateOnly Today = new(2026, 1, 1);
    private readonly string _folder = Path.Combine(Path.GetTempPath(), "militarytrack-tests-" + Guid.NewGuid());
    private readonly WorldMapService _map;

    public WorldMapServiceTests() => _map = Open();

    public void Dispose()
    {
        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
        Directory.Delete(_folder, recursive: true);
    }

    private sealed class FixedClock : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => new(2026, 1, 1, 12, 0, 0, TimeSpan.Zero);
        public override TimeZoneInfo LocalTimeZone => TimeZoneInfo.Utc;
    }

    private WorldMapService Open()
    {
        var configuration = new ConfigurationBuilder()
            .AddInMemoryCollection([new("Database:Path", "new folder/map.db")]).Build();
        var services = new ServiceCollection().AddMilitaryTrackDatabase(configuration, _folder);
        services.Replace(ServiceDescriptor.Singleton<TimeProvider>(new FixedClock()));
        var provider = services.BuildServiceProvider();
        provider.PrepareMilitaryTrackDatabase();
        return provider.GetRequiredService<WorldMapService>();
    }

    /// <summary>A square with this many tanks and one car.</summary>
    private static MapCell Cell(int x, int y, int tanks, double ratio = 1)
    {
        var (latitude, longitude) = Middle(x, y);
        MapVehicle Vehicle(string name, bool military) => new()
        {
            ClassName = name, Confidence = 0.8, IsMilitary = military, Latitude = latitude, Longitude = longitude,
        };
        return new MapCell
        {
            X = x, Y = y, ObservedRatio = ratio, ObservedHa = ratio * WebMap.AreaHa(y),
            Vehicles = [.. Enumerable.Repeat(Vehicle("Armored_Fighting_Vehicle", true), tanks), Vehicle("Civilian_Vehicle", false)],
        };
    }

    private static (double Latitude, double Longitude) Middle(int x, int y) =>
        ((WebMap.North(y) + WebMap.North(y + 1)) / 2, (WebMap.West(x) + WebMap.West(x + 1)) / 2);

    private static readonly GeoLocation Somewhere = new() { Latitude = 33.6, Longitude = -85.98 };

    private Task<int> SaveDetection(int year, params MapCell[] cells) => SaveDetection(year, null, cells);

    private Task<int> SaveDetection(int year, string? name, params MapCell[] cells) => _map.SaveAsync(NewAnalysis.FromDetection(
        new DetectionResult { MapCells = [.. cells], Location = Somewhere, ConfidenceThresholdApplied = 0.35 },
        new Photo($"{year}.tif", new DateOnly(year, 6, 1)), name));

    private Task<int> SaveComparison(int year0, int year1, int tanksBefore, int tanksAfter, int arrived, int left)
    {
        var (latitude, longitude) = Middle(X, Y);
        MovedVehicle Moved() => new() { ClassName = "Armored_Fighting_Vehicle", Latitude = latitude, Longitude = longitude };
        return _map.SaveAsync(NewAnalysis.FromComparison(
            new TacticalMapResult
            {
                MapCellsT0 = [Cell(X, Y, tanksBefore)], MapCellsT1 = [Cell(X, Y, tanksAfter)], Location = Somewhere,
                Arrived = [.. Enumerable.Range(0, arrived).Select(_ => Moved())],
                Left = [.. Enumerable.Range(0, left).Select(_ => Moved())],
            },
            new Photo("t0.tif", new DateOnly(year0, 6, 1)), new Photo("t1.tif", new DateOnly(year1, 6, 1))));
    }

    [Fact]
    public async Task ANewerPhotoReplacesAnOlderOne_AlsoWhenItIsSavedFirst()
    {
        await SaveDetection(2025, Cell(X, Y, 20));
        await SaveDetection(2021, Cell(X, Y, 3), Cell(X + 5, Y, 2));

        var state = await _map.GetStateAsync(Today);

        Assert.Equal(22, state.MilitaryVehicles); // the square that only 2021 shows still counts
        Assert.Equal(2, state.CivilianVehicles);
        Assert.Equal(22, state.MilitaryByClass["Armored_Fighting_Vehicle"]);
        Assert.Equal((new DateOnly(2021, 6, 1), new DateOnly(2025, 6, 1)), (state.Oldest!.Value, state.Newest!.Value));
    }

    [Fact]
    public async Task TheMapCanBeSeenAsItWasKnownEarlier()
    {
        await SaveDetection(2021, Cell(X, Y, 3));
        await SaveDetection(2025, Cell(X, Y, 20));

        Assert.Equal(3, (await _map.GetStateAsync(new DateOnly(2025, 5, 31))).MilitaryVehicles);
        Assert.Equal(20, (await _map.GetStateAsync(new DateOnly(2025, 6, 1))).MilitaryVehicles);
        Assert.Empty((await _map.GetStateAsync(new DateOnly(2020, 1, 1))).Squares);
    }

    [Fact]
    public async Task SavingTheSamePhotoTwiceDoesNotCountItsVehiclesTwice()
    {
        await SaveDetection(2025, Cell(X, Y, 20));
        var once = await _map.GetStateAsync(Today);
        await SaveDetection(2025, Cell(X, Y, 20));
        var twice = await _map.GetStateAsync(Today);

        Assert.Equal((once.MilitaryVehicles, once.ObservedHa), (twice.MilitaryVehicles, twice.ObservedHa));
        Assert.Equal(20, Assert.Single(Assert.Single(twice.Areas).History).Military);
    }

    [Theory]
    [InlineData(1.0, 0.3, 20)] // the edge of a newer photo says little about the square
    [InlineData(1.0, 0.6, 4)]
    [InlineData(0.2, 0.3, 4)] // neither shows most of it: the one that shows more
    public async Task APhotoThatShowsLessOfASquareDoesNotReplaceOneThatShowsMore(double older, double newer, int expected)
    {
        await SaveDetection(2021, Cell(X, Y, 20, older));
        await SaveDetection(2025, Cell(X, Y, 4, newer));

        Assert.Equal(expected, (await _map.GetStateAsync(Today)).MilitaryVehicles);
    }

    [Fact]
    public async Task NeighbouringSquaresWithManyVehiclesAreOneArea_RankedByDensity()
    {
        await SaveDetection(2024, "Depot", Cell(X, Y, 6), Cell(X + 1, Y + 1, 8), Cell(X + 2, Y + 1, 4));
        await SaveDetection(2025, Cell(X + 50, Y, 20));

        var areas = (await _map.GetStateAsync(Today)).Areas;

        Assert.Equal([20, 14], areas.Select(a => a.Military)); // 4 vehicles are within the noise
        Assert.Equal(["", "Depot"], areas.Select(a => a.Name ?? ""));
        Assert.Equal(20 / WebMap.AreaHa(Y), areas[0].PeakDensityPerHa, 6);
        Assert.Equal(2, areas[1].SquareCount);
        Assert.Equal(Middle(X + 1, Y + 1), (areas[1].Latitude, areas[1].Longitude)); // the densest square
    }

    [Fact]
    public async Task AFullYardIsNotHiddenByTheOrdinaryGroundAroundIt()
    {
        // Like Anniston in 2025: one square with 29 vehicles, and its neighbours just above the noise.
        await SaveDetection(2025, "Yard", Cell(X, Y, 29), Cell(X, Y + 1, 5), Cell(X - 1, Y + 2, 9), Cell(X, Y + 2, 8));
        await SaveDetection(2025, "Smaller", Cell(X + 50, Y, 20));

        Assert.Equal(["Yard", "Smaller"], (await _map.GetStateAsync(Today)).Areas.Select(a => a.Name));
    }

    [Fact]
    public async Task AStripAtTheEdgeOfAPhotoIsNotTheDensestPlace()
    {
        await SaveDetection(2025, Cell(X, Y, 5, ratio: 0.02), Cell(X + 50, Y, 15));

        var state = await _map.GetStateAsync(Today);
        Assert.Equal([15, 5], state.Areas.Select(a => a.Military));
        Assert.Equal(2 * 5 / WebMap.AreaHa(Y), state.Squares.Single(s => s.X == X).DensityPerHa, 6);
    }

    [Fact]
    public async Task AreaAcrossThe180DegreeMeridianStaysInOnePiece()
    {
        await SaveDetection(2025, Cell(WebMap.SquaresAround - 1, Y, 10), Cell(0, Y, 10));

        var area = Assert.Single((await _map.GetStateAsync(Today)).Areas);

        Assert.Equal((20, 2), (area.Military, area.SquareCount));
    }

    [Fact]
    public async Task AreaShowsItsCountOnEveryDate_AndHowMuchWasSeen()
    {
        await SaveDetection(2021, Cell(X, Y, 1)); // only one of the two squares
        await SaveDetection(2025, Cell(X, Y, 12), Cell(X + 1, Y, 10));

        var history = Assert.Single((await _map.GetStateAsync(Today)).Areas).History;

        Assert.Equal([(2021, 1, 0.5), (2025, 22, 1.0)], history.Select(h => (h.TakenOn.Year, h.Military, h.SeenRatio)));
    }

    [Fact]
    public async Task MovementIsShownUntilANewerPhotoReplacesIt_AndOnlyOnceIfRepeated()
    {
        await SaveComparison(2021, 2023, 2, 10, arrived: 8, left: 0);
        await SaveComparison(2021, 2023, 2, 10, arrived: 8, left: 0);
        Assert.Equal(8, (await _map.GetStateAsync(Today)).Movements.Count);

        await SaveComparison(2023, 2024, 10, 9, arrived: 1, left: 2);
        var latest = (await _map.GetStateAsync(Today)).Movements;
        Assert.Equal((1, 2), (latest.Count(m => m.Arrived), latest.Count(m => !m.Arrived)));
        Assert.All(latest, m => Assert.Equal((2023, 2024), (m.After.Year, m.Until.Year)));

        await SaveDetection(2025, Cell(X, Y, 9)); // nothing is known about what moved since 2024
        Assert.Empty((await _map.GetStateAsync(Today)).Movements);
        Assert.Equal(8, (await _map.GetStateAsync(new DateOnly(2023, 12, 1))).Movements.Count);
    }

    [Fact]
    public async Task ANewerPhotoOfPartOfTheGroundHidesOnlyTheMovementThere()
    {
        MovedVehicle ArrivedAt(int x)
        {
            var (latitude, longitude) = Middle(x, Y);
            return new() { ClassName = "Armored_Fighting_Vehicle", Latitude = latitude, Longitude = longitude };
        }
        await _map.SaveAsync(NewAnalysis.FromComparison(
            new TacticalMapResult
            {
                MapCellsT0 = [Cell(X, Y, 0), Cell(X + 1, Y, 0)], MapCellsT1 = [Cell(X, Y, 1), Cell(X + 1, Y, 1)],
                Location = Somewhere, Arrived = [ArrivedAt(X), ArrivedAt(X + 1)],
            },
            new Photo("t0.tif", new DateOnly(2021, 6, 1)), new Photo("t1.tif", new DateOnly(2023, 6, 1))));

        await SaveDetection(2025, Cell(X, Y, 1));

        var movement = Assert.Single((await _map.GetStateAsync(Today)).Movements);
        Assert.Equal((X + 1, Y), WebMap.SquareAt(movement.Latitude, movement.Longitude));
    }

    [Fact]
    public async Task SavedAnalysesAreListed_SurviveARestart_AndDisappearCompletelyWhenDeleted()
    {
        await SaveDetection(2021, "  Yard ", Cell(X, Y, 3));
        var comparison = await SaveComparison(2023, 2025, 3, 20, arrived: 17, left: 0);

        var reopened = Open();
        var list = await reopened.ListAsync();
        Assert.Equal(["", "Yard"], list.Select(a => a.Name ?? ""));
        Assert.Equal((true, 17, 0), (list[0].IsComparison, list[0].Arrived, list[0].Left));
        Assert.Equal([("t0.tif", 3), ("t1.tif", 20)], list[0].Photos.Select(p => (p.FileName, p.Military)));

        Assert.True(await reopened.DeleteAsync(comparison));
        Assert.False(await reopened.DeleteAsync(comparison));
        var state = await reopened.GetStateAsync(Today);
        Assert.Equal((3, 0), (state.MilitaryVehicles, state.Movements.Count));
    }

    [Fact]
    public async Task ImpossibleDatesAndImagesWithoutCoordinatesAreRefused()
    {
        await Assert.ThrowsAsync<CannotSaveException>(() => SaveDetection(2027, Cell(X, Y, 1)));
        await Assert.ThrowsAsync<CannotSaveException>(() => SaveComparison(2025, 2021, 1, 1, 0, 0));
        var error = Assert.Throws<CannotSaveException>(
            () => NewAnalysis.FromDetection(new DetectionResult(), new Photo("a.jpg", new DateOnly(2025, 1, 1))));
        Assert.Contains("no coordinates", error.Message);
        Assert.Empty(await _map.ListAsync());
    }

    [Fact]
    public void SquaresAreTheSameOnesAsInTheInferenceService()
    {
        // The values that inference_service/tests/test_map_cells.py checks.
        Assert.Equal((67720, 131072), WebMap.SquareAt(-0.0001, -87));
        Assert.Equal((0, WebMap.SquaresAround - 1), (WebMap.SquareAt(10, 180.0001).X, WebMap.SquareAt(10, 179.9999).X));
        var (latitude, longitude) = Middle(X, Y);
        Assert.Equal((X, Y), WebMap.SquareAt(latitude, longitude));
    }

    [Fact]
    public async Task ArrivalsComeFromTheSamePhotoAsTheVehicles()
    {
        // Two neighbouring scenes of the same dates share a square: the first shows most of it, the later one a strip.
        async Task Save(double ratio, int tanks, int arrived)
        {
            var (latitude, longitude) = Middle(X, Y);
            await _map.SaveAsync(NewAnalysis.FromComparison(
                new TacticalMapResult
                {
                    MapCellsT0 = [Cell(X, Y, 0, ratio)], MapCellsT1 = [Cell(X, Y, tanks, ratio)], Location = Somewhere,
                    Arrived = [.. Enumerable.Range(0, arrived).Select(_ => new MovedVehicle { ClassName = "Armored_Fighting_Vehicle", Latitude = latitude, Longitude = longitude })],
                },
                new Photo("t0.tif", new DateOnly(2021, 6, 1)), new Photo("t1.tif", new DateOnly(2023, 6, 1))));
        }
        await Save(0.9, 8, arrived: 8);
        await Save(0.1, 0, arrived: 0);

        var state = await _map.GetStateAsync(Today);
        Assert.Equal(8, state.MilitaryVehicles);
        Assert.Equal(8, state.Movements.Count);
    }

    [Fact]
    public async Task TomorrowIsNotTheDateOfAPhoto() =>
        await Assert.ThrowsAsync<CannotSaveException>(() => _map.SaveAsync(NewAnalysis.FromDetection(
            new DetectionResult { MapCells = [Cell(X, Y, 1)], Location = Somewhere }, new Photo("a.tif", Today.AddDays(1)))));

    [Fact]
    public async Task PositionsAreThoseOfTheCountedMilitaryVehicles()
    {
        await SaveDetection(2021, Cell(X, Y, 3), Cell(X + 5, Y, 2)); // the first square is replaced in 2025
        await SaveDetection(2025, Cell(X, Y, 4));

        var state = await _map.GetStateAsync(Today);
        Assert.Equal(state.MilitaryVehicles, state.MilitaryPositions.Count);
        Assert.Equal([(X, 4), (X + 5, 2)], state.MilitaryPositions
            .GroupBy(v => WebMap.SquareAt(v.Latitude, v.Longitude).X).OrderBy(g => g.Key).Select(g => (g.Key, g.Count())));
        Assert.Equal(5, (await _map.GetStateAsync(new DateOnly(2022, 1, 1))).MilitaryPositions.Count);
    }

    [Fact]
    public void APhotoWithoutUsableGroundCannotBeSaved() =>
        Assert.Contains("no ground", Assert.Throws<CannotSaveException>(() => NewAnalysis.FromDetection(
            new DetectionResult { MapCells = [], Location = Somewhere }, new Photo("pole.tif", new DateOnly(2022, 5, 6)))).Message);

    [Theory]
    [InlineData(0.35, 0.3501, null)]
    [InlineData(0.6, 0.3, "T0 is too coarse")]
    [InlineData(0.3, 0.6, "T1 is too coarse")]
    public void TooCoarsePhotosCannotBeSaved(double gsd0, double gsd1, string? problem)
    {
        var comparison = new TacticalMapResult { MapCellsT0 = [Cell(X, Y, 1)], MapCellsT1 = [Cell(X, Y, 1)], Location = Somewhere, GsdMPerPx = gsd0, GsdT1MPerPx = gsd1 };
        var detection = new DetectionResult { MapCells = [Cell(X, Y, 1)], Location = Somewhere, GsdMPerPx = Math.Max(gsd0, gsd1) };
        var photo = new Photo("a.tif", new DateOnly(2025, 6, 1));
        if (problem is null)
        {
            Assert.Equal([gsd0, gsd1], NewAnalysis.FromComparison(comparison, photo, photo).Observations.Select(o => o.GsdMPerPx));
            Assert.Null(NewAnalysis.WhyNot(detection));
            return;
        }

        Assert.StartsWith(problem, Assert.Throws<CannotSaveException>(() => NewAnalysis.FromComparison(comparison, photo, photo)).Message);
        Assert.Contains("0.6 m/px", Assert.Throws<CannotSaveException>(() => NewAnalysis.FromDetection(detection, photo)).Message);
    }
}
