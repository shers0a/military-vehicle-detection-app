using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Design;

namespace MilitaryTrack.Data;

public sealed class MapDbContext(DbContextOptions<MapDbContext> options) : DbContext(options)
{
    public DbSet<Analysis> Analyses => Set<Analysis>();
    public DbSet<Observation> Observations => Set<Observation>();
    public DbSet<ObservedSquare> Squares => Set<ObservedSquare>();
    public DbSet<ObservedVehicle> Vehicles => Set<ObservedVehicle>();
    public DbSet<Movement> Movements => Set<Movement>();

    protected override void OnModelCreating(ModelBuilder model)
    {
        model.Entity<Observation>().HasIndex(o => o.TakenOn);
    }
}

/// <summary>Used only by the dotnet-ef tool: dotnet ef migrations add Name --project src/MilitaryTrack.Data</summary>
internal sealed class DesignTimeFactory : IDesignTimeDbContextFactory<MapDbContext>
{
    public MapDbContext CreateDbContext(string[] args) =>
        new(new DbContextOptionsBuilder<MapDbContext>().UseSqlite("Data Source=design-time.db").Options);
}
