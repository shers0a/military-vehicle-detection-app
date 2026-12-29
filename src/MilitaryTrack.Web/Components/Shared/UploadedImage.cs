using MilitaryTrack.Core.Dtos;

namespace MilitaryTrack.Web.Components.Shared;

public sealed record UploadedImage(string FileName, string ContentType, byte[] Bytes, ImagePreview? Preview = null)
{
    /// <summary>Something the browser can show: the service's JPEG for a TIFF, otherwise the file itself.</summary>
    public string DataUrl { get; } = Preview is null
        ? $"data:{ContentType};base64,{Convert.ToBase64String(Bytes)}"
        : $"data:image/jpeg;base64,{Preview.JpegBase64}";

    /// <summary>Null when the file does not say, so the user has to.</summary>
    public double? GsdMPerPx => Preview?.GsdMPerPx;

    /// <summary>TIFF, recognised by its first bytes like the service does, whatever the file is called.</summary>
    public static bool NeedsPreview(ReadOnlySpan<byte> file) =>
        file.StartsWith("II*\0"u8) || file.StartsWith("MM\0*"u8) || file.StartsWith("II+\0"u8) || file.StartsWith("MM\0+"u8);

    public Stream OpenStream() => new MemoryStream(Bytes, writable: false);
}
