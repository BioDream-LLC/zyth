# nexrad

NEXRAD Level II weather radar data (the US WSR-88D network) in plain Zyth: read volumes and
real-time chunks into tensors, and grid the sweeps into a 3D box of cells on the GPU or the
CPU. STATUS items 200 and 201 (Hyper Radar HR2 and HR3).

```zyth
use nexrad.{read, realtime}
use nexrad.grid.{box, to_grid_cpu}
use nexrad.gpu.{to_grid, texture}

let v = read("KATX20261221_001245_V06")?        // whole volume; .gz and ARCHIVE2 files too
let s = v.sweeps[0]
let z = s.moment("REF")?                          // REF VEL SW ZDR PHI RHO CFP
print(v.site, v.vcp_number, s.elevation, s.radials, z.gates, z.first, z.spacing)
let dbz = z.data()                                // f64 [radials, gates], NaN where no value

let g = box(47.66, -123.30, nx: 150, ny: 150, nz: 21, dx: 2000.0, dz: 500.0)
let grid = to_grid([v, read("KLGX20261221_000932_V06")?], "REF", g)?   // f32 [nz, ny, nx]
let vol = texture(grid)                           // r16f 3D texture for scene3d's Volume
```

## Modules

- `nexrad` (src/lib.zyth): `read(path)`, `parse(bytes)` give a `Volume` (header, site place,
  `vcp: ?Vcp` from message 5, `status: ?Status` from message 2, `clutter_map` (message 15) and
  `bypass_map` (message 13), `adaptation` (message 18: every field of MetPy's table, which
  src/adaptation.zyth holds, BSD-3-Clause, with `describe(name)`), `model_data` (message 29,
  bytes only), `sweeps`, message counts). Compressed message 31 radials (bzip2 or zlib) are
  read too.
  A `Sweep` has azimuths, elevations, times and status per radial, Nyquist velocity,
  unambiguous range and `moments`; a `Moment` keeps the codes as sent (u16 [radials, gates])
  with scale and offset, and gives `data()` (f64, NaN for no value), `data32()`, `valid()`,
  `folded()` (range folded) and `ranges()`. `v.sweeps_of("REF")` lists one sweep per
  elevation angle (split cuts and SAILS repeats left out), lowest first. `records(bytes)`
  gives the decompressed LDM records. `realtime()` takes the chunks of one volume as they
  arrive (`rt.push(chunk)?`, `rt.volume()`, `rt.done`); `chunk_kind(key)`, `chunk_number(key)`.
- `nexrad.live` (src/live.zyth, native only): anonymous HTTPS reads of NOAA's buckets:
  `fetch_volume(key)`, `newest_volume_key(site, day:)`, `newest_volume(site)`,
  `newest_chunk_volume(site, complete:)`, `chunk_keys(site, n)`, `fetch_chunks(site, n, after:)`.
- `nexrad.grid` (src/grid.zyth, no GPU): `box(lat, lon, nx:, ny:, nz:, dx:, dy:, dz:, z0:)`,
  `to_grid_cpu(volumes, moment, box, method: "linear" | "nearest", blend: "distance" |
  "nearest", k: 4/3, radius:, beam: 0.95, min_weight: 0.5)`, `beam_inverse(s, h)`, and
  `tatan`, `tatan2`, `tasin` (inverse trigonometry on f64 tensors).
- `nexrad.gpu` (src/gpu.zyth): `to_grid(...)` with the same arguments as a `zyth.gfx`
  compute pass, and `texture(grid, fill:, format:)`.

The gridding: each cell's centre is turned into latitude and longitude (azimuthal
equidistant plane around the box's centre), its ground distance and bearing from each radar
are taken on the sphere, and the 4/3 effective Earth radius gives the slant range and the
elevation the radar sees it at. The value is read in the two sweeps around that elevation
(nearest gate and radial, or bilinear in range and azimuth) and interpolated linearly between
them; nothing below the lowest or above the highest sweep by more than half a beam width.
Radars that see a cell are blended by 1 / (1 + (r / 1 km)^2), or the nearest one wins.

## Example

`examples/radar3d.zyth` grids KATX and KLGX on the GPU (300 x 300 x 48 cells) and draws them
with scene3d's volume ray marcher (`--png out.png`, and two whole volumes as arguments).

## Tests

`zyth test` here (crates/zyth-cli/tests/nexrad.rs runs it, and tests/gpu_grid.zyth in builds
that draw). The numbers come from Python tools, kept with the scripts that made them:
`tests/make_fixtures.py` fetches the real files (NOAA NEXRAD Level II through Unidata on AWS
open data, public domain) and cuts them down; `tests/make_reference.py` writes MetPy 1.7.1's
reading of them (reference.json, reference_full.json); `tests/make_grid_reference.py` writes
Py-ART 2.3.0's `grid_from_radars` grids (grid_reference.json). With `ZYTH_TEST_NOAA=1` the
tests also fetch three whole volumes and the newest real-time volume.

| file | what |
| --- | --- |
| katx_part.ar2v, klgx_part.ar2v | header, metadata record and 3 radial records of a KATX and a KLGX volume in rain (2026-12-21) |
| ktlx_2025.ar2v | a whole KTLX clear-air volume, VCP 35 (2025-12-20) |
| ktlx_1999.gz | a whole KTLX volume of 1999-05-03 in the old format (ARCHIVE2, message 1) |
| katx_chunk_001_S ... 004_I | the first four real-time chunks of KATX volume 370 (2026-12-20) |

Storm cores in these grids, their tracks from scan to scan and flights against them: packages/storm.
