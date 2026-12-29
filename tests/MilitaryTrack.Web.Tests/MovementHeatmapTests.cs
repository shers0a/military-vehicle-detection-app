using System.Globalization;
using System.Xml.Linq;
using Microsoft.AspNetCore.Components;
using Microsoft.AspNetCore.Components.Web;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging.Abstractions;
using MilitaryTrack.Core.Dtos;
using MilitaryTrack.Web.Components.Shared;

namespace MilitaryTrack.Web.Tests;

public class MovementHeatmapTests
{
    /// <summary>250 x 100 pixels in sectors of 100 pixels: three columns, of which the last is cut off, and one row.</summary>
    private static TacticalMapResult Result() => new()
    {
        ImageWidth = 250, ImageHeight = 100, GsdMPerPx = 0.5, GridSizeM = 50, BinsX = 3, BinsY = 1,
        ArrivedMatrix = [[2], [null], [1]],
        LeftMatrix = [[1], [null], [0]],
        Arrived = [new() { ClassName = "Large_<b>Vehicle", Confidence = 0.8, X = 240.5, Y = 30 }],
        Left = [new() { ClassName = "Civilian_Vehicle", Confidence = 0.5, X = 10, Y = 90 }],
    };

    private static async Task<XElement> DrawAsync(TacticalMapResult result)
    {
        await using var services = new ServiceCollection().BuildServiceProvider();
        await using var renderer = new HtmlRenderer(services, NullLoggerFactory.Instance);
        var html = await renderer.Dispatcher.InvokeAsync(async () => (await renderer.RenderComponentAsync<MovementHeatmap>(
            ParameterView.FromDictionary(new Dictionary<string, object?> { ["Result"] = result, ["ImageUrl"] = "data:t0" }))).ToHtmlString());
        return XElement.Parse(html[html.IndexOf("<svg", StringComparison.Ordinal)..(html.IndexOf("</svg>", StringComparison.Ordinal) + 6)]);
    }

    private static double[] Numbers(XElement element, params string[] names) =>
        [.. names.Select(n => double.Parse(element.Attribute(n)!.Value, CultureInfo.InvariantCulture))];

    [Fact]
    public async Task SectorsLieOnTheirPartOfThePhoto()
    {
        var svg = await DrawAsync(Result());

        Assert.Equal("data:t0", svg.Element("image")!.Attribute("href")!.Value);
        Assert.Equal(
            [
                [0, 0, 50, 100], // the first sector is split: left, then arrived
                [50, 0, 50, 100],
                [100, 0, 100, 100], // not covered
                [200, 0, 50, 100], // ends with the photo
            ],
            svg.Elements("rect").Select(r => Numbers(r, "x", "y", "width", "height")));
        Assert.Equal(["−1", "+2", "+1"], svg.Elements("text").Select(t => t.Value)); // none for the unknown sector
    }

    [Theory]
    [InlineData("en-US")]
    [InlineData("ro-RO")] // writes 240,5
    public async Task VehiclesAreDrawnAtTheirPlace(string culture)
    {
        CultureInfo.CurrentCulture = new CultureInfo(culture);
        var svg = await DrawAsync(Result());

        Assert.Equal([[10, 90], [240.5, 30]], svg.Elements("circle").Select(c => Numbers(c, "cx", "cy")));
        var titles = svg.Elements("circle").Select(c => c.Element("title")!.Value).ToList();
        Assert.StartsWith("Left: Civilian Vehicle", titles[0]);
        Assert.StartsWith("Arrived: Large <b>Vehicle", titles[1]); // text, not HTML
    }
}
