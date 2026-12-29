namespace MilitaryTrack.Data.Tests;

public class FileDatesTests
{
    [Theory]
    [InlineData("al_m_3308517_sw_16_030_20250707.tif", "2025-07-07")]
    [InlineData("al_m_3308517_sw_16_060_20230801_20231127.tif", "2023-08-01")] // taken, published
    [InlineData("S2A_MSIL2A_20240512T182921_N0510.tif", "2024-05-12")]
    [InlineData("yard 2025-07-07 cut.tif", "2025-07-07")]
    [InlineData("ann25_yard.tif", null)]
    [InlineData("20251340.tif", null)] // no such month
    [InlineData("20270101.tif", null)] // not taken yet
    [InlineData("scan_120250707.tif", null)] // part of a longer number
    public void FindsTheDateThePhotoWasTaken(string fileName, string? expected) =>
        Assert.Equal(expected, FileDates.Find(fileName, new DateOnly(2026, 1, 1))?.ToString("yyyy-MM-dd"));
}
