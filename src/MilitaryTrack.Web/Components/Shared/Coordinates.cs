using System.Globalization;

namespace MilitaryTrack.Web.Components.Shared;

public static class Coordinates
{
    /// <summary>For example "33.62750° N, 85.98190° W". Five decimals are about one metre.</summary>
    public static string Format(double latitude, double longitude) => string.Create(
        CultureInfo.InvariantCulture,
        $"{Math.Abs(latitude):F5}° {(latitude < 0 ? "S" : "N")}, {Math.Abs(longitude):F5}° {(longitude < 0 ? "W" : "E")}");
}
