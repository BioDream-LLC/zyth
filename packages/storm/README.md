# storm

Storm cores in 3D radar grids, their tracks from scan to scan, and how close flights will
come to them as they move (Hyper Radar HR16 and HR17; STATUS items 214 and 215). Plain Zyth
on `zyth.gfx` compute passes, with the `geo` package beside it (and `nexrad` for the tests on
real scans).

```zyth
use storm.{grid_of, cores, tracker}
use storm.gpu.{label, field}
use storm.route.{points, hazards}
use geo.routes.{ahead}

let g = grid_of(box)                                   // a nexrad.grid box
var tr = tracker(g)
for (t, dbz) in scans {                                // f32 [nz, ny, nx] dBZ, oldest first
    let lab = label(dbz, threshold: 50.0)              // on the GPU; dbz.label(...) on the CPU
    tr.update(cores(dbz, g, labels: Some(lab)), t)
}
for t in tr.tracks { print("{t.id}: {t.speed:.1f} m/s toward {t.heading:.0f}, {t.max:.0f} dBZ, top {t.top} m") }

// where 15,000 flights will be each minute of the next hour, against the storms as they move
let a = ahead(lat, lon, dest_lat, dest_lon, speed, alt, n: 60, step: 60.0)
let f = field(dbz, g, threshold: 50.0)                 // once per scan
let d = f.query(points(g, a), lab, tr.velocities())    // metres to the nearest core then, its label
for h in hazards(d, a, within: 10000.0) { print("flight {h.flight} meets core {h.label} in {h.t} s") }
```

- **Labels** come from the standard library (`t.label(threshold:, connectivity: 6 | 26)`,
  `labels.components(values, cell:)`, `mask.distance_transform(sampling:, index:)`, spec 16.2)
  and are SciPy's (`ndimage.label` numbering, `center_of_mass`, `maximum`, `find_objects`,
  `distance_transform_edt`). `storm.gpu.label` gives the same labels from three compute passes
  (union-find with `atomicMin`, Playne and Hawick 2018).
- **Cores** (`cores`): each component's cells, volume (km³), centroid (metres in the grid's
  frame and latitude/longitude), peak and where, top, bounding box.
- **Tracks** (`tracker`, `tr.update(cores, time)`): each previous core is moved by its
  track's motion over the time between scans and laid over the new labels; it is linked to the
  new cores it overlaps (at least `min_overlap` of the smaller one) or, without overlap, to the
  nearest within `max_speed` (40 m/s) of where it should be. The best links continue tracks;
  another new core linked to a continued track is a split (a new track with `split_from`,
  taking the parent's motion); another track linked to a taken core is a merge (it ends with
  `merged_into`; the other lists it in `merged_from`). Motion is smoothed (`alpha` 0.6 for the
  newest step) and kept as it was through a split or merge, where the centroid jumps.
  `t.speed` (m/s), `t.heading` (degrees toward which it moves), `t.path`, `t.predict(dt)`.
- **Distance field** (`storm.gpu.field`): jump flooding (log2(size) + 1 passes) gives every
  cell its nearest core cell; `f.query(points, labels, velocities)` answers, for each point
  (x, y, z, t seconds ahead), how far it is from the nearest core's cell where that core will
  be after t (the point is moved back by that core's motion) and which core. `storm.route`
  has the same on the CPU from the exact distance transform (`nearest_cpu`, `near_cpu`).

Tests (`zyth test` here; crates/zyth-cli/tests/storm.rs also runs tests/gpu_test.zyth and
bench/flights.zyth in builds that draw):

- tests/label_test.zyth: the CPU labels, components and distances against SciPy 1.18.1 on
  four made-up fields (tests/make_reference.py; 648 components, 6- and 26-connectivity, 2D and
  3D): equal labels, cells, boxes, maxima, centroids within 1e-9, distances within 1e-12.
- tests/track_test.zyth: invented storms over six scans: a track at 15 m/s east and one at
  14.1 m/s south-east measured within 1 m/s and 4 degrees, a split, a merge, a late storm; the
  route maths on tensors against geo's scalar formulas; a point inside a core only when the
  core has moved onto it; a flight meeting a moving storm.
- tests/real_test.zyth (`ZYTH_TEST_NOAA=1`): two KTLX scans of 2013-05-20 (20:08:11 and
  20:12:29 UTC), fetched anonymously: the Moore supercell is followed at 9.5 m/s toward 63
  degrees (its tornado's path: about 10 m/s east-north-east).
- tests/gpu_test.zyth: GPU labels equal the CPU's (also on a 300 x 300 x 48 field, 100
  components); jump flooding is exact for 99.999% of 4.3 million cells and never more than
  362 m over.
- bench/flights.zyth: 15,000 flights x 60 samples against 38 moving cores.

Numbers on this machine, where the "GPU" is lavapipe (Mesa's software Vulkan on 24 CPU cores;
WSL gives no access to the real GPU): 300 x 300 x 48 labels 21-38 ms on the CPU, 210-260 ms
through the GPU path (upload, three passes, read back, renumber); the distance field of 3.84
million cells 440 ms (10 passes), the query of 900,000 points 48 ms there against 108 ms +
120 ms on the CPU; the routes on tensors 50 ms.

Not done: no real GPU or browser run; storms are matched by overlap and distance with a
greedy choice (not an optimal assignment as TITAN's); the query takes the motion of the core
nearest the point now (a point between two cores moving differently may be judged against the
wrong one); cores are cells above one threshold (no multi-threshold or watershed splitting of
touching cells).
