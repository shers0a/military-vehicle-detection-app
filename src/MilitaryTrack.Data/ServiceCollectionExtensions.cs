using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace MilitaryTrack.Data;

public static class ServiceCollectionExtensions
{
    /// <summary>Saved analyses in one SQLite file, "Database:Path" in the configuration, relative to
    /// <paramref name="baseFolder"/>.</summary>
    public static IServiceCollection AddMilitaryTrackDatabase(
        this IServiceCollection services, IConfiguration configuration, string baseFolder)
    {
        var path = Path.GetFullPath(configuration["Database:Path"] ?? "data/militarytrack.db", baseFolder);
        services.AddDbContextFactory<MapDbContext>(options => options.UseSqlite(new Microsoft.Data.Sqlite.SqliteConnectionStringBuilder { DataSource = path }.ToString()));
        services.AddSingleton(TimeProvider.System);
        services.AddSingleton<WorldMapService>();
        return services;
    }

    /// <summary>Creates the file, or updates one from an older version. Call once at startup.</summary>
    public static void PrepareMilitaryTrackDatabase(this IServiceProvider services)
    {
        using var db = services.GetRequiredService<IDbContextFactory<MapDbContext>>().CreateDbContext();
        Directory.CreateDirectory(Path.GetDirectoryName(db.Database.GetDbConnection().DataSource)!);
        db.Database.Migrate();
    }
}
