using System.Globalization;
using System.Text.RegularExpressions;

namespace MilitaryTrack.Data;

public static partial class FileDates
{
    /// <summary>The first date in a file name, such as m_3308517_sw_16_030_20250707.tif or yard 2025-07-07.tif.
    /// In names with two (aerial surveys: taken, published), the first is when the photo was taken.</summary>
    public static DateOnly? Find(string fileName, DateOnly today)
    {
        foreach (Match match in DatePattern().Matches(fileName))
        {
            var digits = match.Groups[1].Value + match.Groups[2].Value + match.Groups[3].Value;
            if (DateOnly.TryParseExact(digits, "yyyyMMdd", CultureInfo.InvariantCulture, DateTimeStyles.None, out var date)
                && date <= today)
            {
                return date;
            }
        }

        return null;
    }

    [GeneratedRegex(@"(?<![0-9])((?:19|20)[0-9]{2})[-_. ]?([0-9]{2})[-_. ]?([0-9]{2})(?![0-9])")]
    private static partial Regex DatePattern();
}
