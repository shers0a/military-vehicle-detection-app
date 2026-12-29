namespace MilitaryTrack.Data;

/// <summary>The fixed squares that every analysis is saved in: ordinary web map tiles at zoom 18, 153 m wide
/// at the equator and 127 m at 34 degrees. inference_service/app/map_cells.py assumes the same.</summary>
public static class WebMap
{
    public const int Zoom = 18;
    public const int SquaresAround = 1 << Zoom;
    private const double EarthCircumferenceM = 40_075_016.686;

    /// <summary>X counts eastwards from 180 W, Y southwards from 85 N.</summary>
    public static (int X, int Y) SquareAt(double latitude, double longitude)
    {
        var x = (int)Math.Floor((longitude + 180) / 360 * SquaresAround);
        var y = (int)Math.Floor((0.5 - Math.Atanh(Math.Sin(latitude * Math.PI / 180)) / (2 * Math.PI)) * SquaresAround);
        return (Wrap(x), y);
    }

    /// <summary>East of the 180 degree meridian, X starts again at 0.</summary>
    public static int Wrap(int x) => ((x % SquaresAround) + SquaresAround) % SquaresAround;

    public static double West(int x) => (double)x / SquaresAround * 360 - 180;

    public static double North(int y) => Math.Atan(Math.Sinh(Math.PI * (1 - 2.0 * y / SquaresAround))) * 180 / Math.PI;

    public static double AreaHa(int y)
    {
        var latitude = (North(y) + North(y + 1)) / 2 * Math.PI / 180;
        var side = EarthCircumferenceM / SquaresAround * Math.Cos(latitude);
        return side * side / 10_000;
    }
}
