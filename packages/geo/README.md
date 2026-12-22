# geo

Geographic maths and map data in plain Zyth (no GPU). Angles are degrees, distances and heights
metres. `zyth test` in this folder runs the package's tests (reference numbers from the Python
libraries named in `tests/make_*.py`).

| Module | What it does |
| --- | --- |
| `geo` | WGS84 and Earth-centred coordinates, great circles, east-north-up frames, azimuth/elevation/range, aircraft attitude, radar beam heights |
| `geo.geodesic` | Karney's geodesics on the ellipsoid (GeographicLib 2.1) |
| `geo.proj` | Web Mercator, plate carrée, Lambert conformal conic, polar stereographic |
| `geo.tiles` | z/x/y map tiles, quadkeys, URL templates, tiles covering a box |
| `geo.geojson` | GeoJSON into `Feature`s (points, lines, polygons with holes, properties) |
| `geo.mvt` | Mapbox vector tiles (MVT 2.1) |
| `geo.earcut` | polygons cut into triangles (a port of earcut 2.2.4) |
| `geo.pmtiles` | PMTiles v3 archives: header, directories, leaf directories, tiles by z/x/y from a file, a URL (range requests) or memory; a writer |
| `geo.elevation` | Terrarium and Terrain-RGB elevation pictures to heights and back; tiles from the AWS open data bucket `elevation-tiles-prod`, files or PMTiles; heights at any place |
| `geo.gibs` | NASA GIBS satellite tiles: GOES-East/West layers, URL templates, the time dimension |
| `geo.shapefile` | ESRI shapefiles (`.shp`, `.shx`, `.dbf`, `.cpg`, `.prj`): points, lines, polygons with holes, Z and M, attributes; one record at a time through the index |

```zyth
use geo.pmtiles.{open}
use geo.elevation.{aws_terrarium}
use geo.shapefile.{select}

var pm = open("https://example.org/basemap.pmtiles")?
let layers = pm.vector(14, 8186, 5448)?
var dem = aws_terrarium(cache: ".zyth/dem")
print(dem.height_at(36.578581, -118.291995, 14)?)         // about 4,412 m
let bravo = select("Class_Airspace.shp", |p| p["CLASS"] == "B")?
```

Network sources (`geo.pmtiles` URLs, `geo.elevation`, `geo.gibs`) need `zyth.net`, so they run in
native programs; scene3d draws the same tiles on its globe (`scene3d.pmtiles_tiles`,
`scene3d.gibs_tiles`, `scene3d.tilenet`). Not done: PMTiles in a web page (no byte fetch in the
browser runtime yet), brotli/zstd archives. Full reference: ZYTH-SPEC.md sections 19.3 and 19.31.
