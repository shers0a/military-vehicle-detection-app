using System.Net;
using System.Text;

namespace MilitaryTrack.Core.Tests;

public class InferenceClientTests
{
    private sealed class StubHandler(HttpStatusCode status, string json) : HttpMessageHandler
    {
        // Read during SendAsync: the client disposes the request content once the call returns.
        public string? LastRequestBody { get; private set; }

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            LastRequestBody = request.Content is null ? null : await request.Content.ReadAsStringAsync(ct);
            return new HttpResponseMessage(status)
            {
                Content = new StringContent(json, Encoding.UTF8, "application/json"),
            };
        }
    }

    private static (InferenceClient Client, StubHandler Handler) CreateClient(HttpStatusCode status, string json)
    {
        var handler = new StubHandler(status, json);
        var http = new HttpClient(handler) { BaseAddress = new Uri("http://inference.test/") };
        return (new InferenceClient(http), handler);
    }

    private static MemoryStream FakeImage() => new([1, 2, 3]);

    [Fact]
    public async Task DetectAsync_MapsSnakeCaseJsonToDtos()
    {
        var (client, _) = CreateClient(HttpStatusCode.OK, """
            {
              "image_width": 200, "image_height": 100, "total_objects": 1,
              "counts": { "Armored_Fighting_Vehicle": 1 },
              "detections": [ { "class_name": "Armored_Fighting_Vehicle", "confidence": 0.9, "bbox": [10, 10, 30, 30], "latitude": 33.6, "longitude": -85.9 } ],
              "model_device": "cpu", "confidence_threshold_applied": 0.35,
              "gsd_m_per_px": 0.6, "warnings": ["too coarse"],
              "location": { "latitude": 33.61, "longitude": -85.98, "bounds": [-86, 33, -85, 34], "crs": "EPSG:26916" },
              "map_cells": [ { "x": 68465, "y": 104857, "observed_ha": 1.5, "observed_ratio": 0.93, "vehicles": [
                { "class_name": "Armored_Fighting_Vehicle", "confidence": 0.9, "is_military": true, "latitude": 33.6, "longitude": -85.9 } ] } ]
            }
            """);

        var result = await client.DetectAsync(FakeImage(), "a.png");

        Assert.Equal(200, result.ImageWidth);
        Assert.Equal(1, result.Counts["Armored_Fighting_Vehicle"]);
        Assert.Equal([10.0, 10, 30, 30], result.Detections.Single().Bbox);
        Assert.Equal((33.6, -85.9), (result.Detections[0].Latitude, result.Detections[0].Longitude));
        Assert.Equal((33.61, -85.98), (result.Location!.Latitude, result.Location.Longitude));
        Assert.Equal([-86.0, 33, -85, 34], result.Location.Bounds);
        var cell = Assert.Single(result.MapCells!);
        Assert.Equal((68465, 104857, 1.5, 0.93), (cell.X, cell.Y, cell.ObservedHa, cell.ObservedRatio));
        var vehicle = Assert.Single(cell.Vehicles);
        Assert.Equal(("Armored_Fighting_Vehicle", 0.9, true), (vehicle.ClassName, vehicle.Confidence, vehicle.IsMilitary));
        Assert.Equal((33.6, -85.9), (vehicle.Latitude, vehicle.Longitude));
        Assert.Equal("cpu", result.ModelDevice);
        Assert.Equal(0.6, result.GsdMPerPx);
        Assert.Equal(["too coarse"], result.Warnings);
    }

    [Theory]
    [InlineData("""{ "image_width": 9000, "gsd_m_per_px": null, "location": null, "jpeg_base64": "/9j/" }""", null, null)]
    [InlineData("""{ "image_width": 9000, "gsd_m_per_px": 0.3, "location": { "crs": "EPSG:4326" }, "jpeg_base64": "/9j/" }""", 0.3, "EPSG:4326")]
    public async Task GetPreviewAsync_MapsFilesWithAndWithoutCoordinates(string json, double? gsd, string? crs)
    {
        var (client, handler) = CreateClient(HttpStatusCode.OK, json);

        var preview = await client.GetPreviewAsync(FakeImage(), "a.tif");

        Assert.Contains("name=file; filename=a.tif", handler.LastRequestBody);
        Assert.Equal((9000, "/9j/"), (preview.ImageWidth, preview.JpegBase64));
        Assert.Equal((gsd, crs), (preview.GsdMPerPx, preview.Location?.Crs));
    }

    [Fact]
    public async Task DetectAsync_SendsOptionsAsInvariantCultureFormFields()
    {
        var (client, handler) = CreateClient(HttpStatusCode.OK, """{ "counts": {}, "detections": [] }""");

        await client.DetectAsync(FakeImage(), "a.png", new() { ConfidenceThreshold = 0.5, SliceSize = 512, GsdMPerPx = 0.3 });

        var body = handler.LastRequestBody!;
        Assert.Contains("name=confidence_threshold", body);
        Assert.Contains("0.5", body); // never "0,5", whatever the server's locale is
        Assert.Contains("name=slice_size", body);
        Assert.Matches(@"name=gsd_m_per_px\s+0\.3\s", body);
        Assert.DoesNotContain("name=overlap_ratio", body); // unset options are not sent
    }

    [Fact]
    public async Task GetTacticalMapAsync_SendsFilesAndSettingsWithTheNamesTheServiceExpects()
    {
        var (client, handler) = CreateClient(HttpStatusCode.OK, """{ "arrived_matrix": [] }""");

        await client.GetTacticalMapAsync(FakeImage(), "t0.png", FakeImage(), "t1.png",
            new() { ConfidenceThreshold = 0.45, GsdMPerPx = 0.6, GridSizeM = 25 });

        var body = handler.LastRequestBody!;
        Assert.Contains("name=file_t0; filename=t0.png", body);
        Assert.Contains("name=file_t1; filename=t1.png", body);
        Assert.Matches(@"name=confidence_threshold\s+0\.45\s", body);
        Assert.Matches(@"name=gsd_m_per_px\s+0\.6\s", body);
        Assert.Matches(@"name=grid_size_m\s+25\s", body);
    }

    [Fact]
    public async Task GetTacticalMapAsync_MapsMovementAndKeepsUncoveredSectorsAsNull()
    {
        var (client, _) = CreateClient(HttpStatusCode.OK, """
            { "bins_x": 2, "bins_y": 2, "arrived_matrix": [[null, null], [0, 1]], "left_matrix": [[null, null], [0, 2]],
              "arrived": [{ "class_name": "Large_Military_Vehicle", "confidence": 0.7, "x": 12.5, "y": 30, "latitude": 33.6, "longitude": -85.9 }],
              "left": [{ "class_name": "Small_Military_Vehicle", "confidence": 0.5, "x": 1, "y": 2, "latitude": null, "longitude": null }],
              "t0_coverage_ratio": 0.5, "alignment_points": 120,
              "alignment_method": "coordinates_corrected", "alignment_correction_m": 1.9, "gsd_m_per_px": 0.3, "gsd_t1_m_per_px": 0.6,
              "map_cells_t0": [{ "x": 1, "y": 2, "vehicles": [] }], "map_cells_t1": null }
            """);

        var result = await client.GetTacticalMapAsync(FakeImage(), "t0.png", FakeImage(), "t1.png");

        Assert.Equal([null, null], result.ArrivedMatrix[0]); // unknown, not "no change"
        Assert.Equal([0, 1], result.ArrivedMatrix[1]);
        Assert.Equal([0, 2], result.LeftMatrix[1]);
        var arrived = Assert.Single(result.Arrived);
        Assert.Equal((12.5, 30, 33.6, -85.9), (arrived.X, arrived.Y, arrived.Latitude, arrived.Longitude));
        Assert.Null(Assert.Single(result.Left).Latitude);
        Assert.Equal(0.5, result.T0CoverageRatio);
        Assert.Equal(120, result.AlignmentPoints);
        Assert.Equal((0.3, 0.6), (result.GsdMPerPx, result.GsdT1MPerPx));
        Assert.Equal((1, 2), (result.MapCellsT0![0].X, result.MapCellsT0[0].Y));
        Assert.Null(result.MapCellsT1); // no coordinates, not "nothing seen"
        Assert.Equal(("coordinates_corrected", 1.9), (result.AlignmentMethod, result.AlignmentCorrectionM));
    }

    [Fact]
    public async Task ErrorWithStringDetail_ThrowsWithThatMessageAndStatus()
    {
        var (client, _) = CreateClient(HttpStatusCode.ServiceUnavailable, """{ "detail": "No model weights found." }""");

        var ex = await Assert.ThrowsAsync<InferenceServiceException>(() => client.DetectAsync(FakeImage(), "a.png"));

        Assert.Equal(HttpStatusCode.ServiceUnavailable, ex.StatusCode);
        Assert.Equal("No model weights found.", ex.Message);
    }

    [Fact]
    public async Task ValidationError_IsFormattedAsFieldAndMessage()
    {
        var (client, _) = CreateClient(HttpStatusCode.UnprocessableEntity, """
            { "detail": [
                { "type": "less_than_equal", "loc": ["body", "confidence_threshold"], "msg": "Input should be less than or equal to 1" },
                { "type": "greater_than_equal", "loc": ["body", "slice_size"], "msg": "Input should be greater than or equal to 64" }
            ] }
            """);

        var ex = await Assert.ThrowsAsync<InferenceServiceException>(() => client.DetectAsync(FakeImage(), "a.png"));

        Assert.Equal(
            "confidence_threshold: Input should be less than or equal to 1; slice_size: Input should be greater than or equal to 64",
            ex.Message);
    }

    [Fact]
    public async Task ErrorWithoutJsonBody_FallsBackToReasonPhrase()
    {
        var (client, _) = CreateClient(HttpStatusCode.BadGateway, "<html>proxy error</html>");

        var ex = await Assert.ThrowsAsync<InferenceServiceException>(() => client.GetHealthAsync());

        Assert.Equal(HttpStatusCode.BadGateway, ex.StatusCode);
        Assert.Equal("Bad Gateway", ex.Message);
    }
}
