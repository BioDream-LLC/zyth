"""Makes the shapefile test files and their reference readings (STATUS item 212).

Run with a Python that has pyshp 3: python make_shapefile.py
Writes tests/data/shp/: airspace (invented Class B/C/D airspace polygons, one with a hole
and one in two parts, with text, number, logical and date attributes and UTF-8 names), routes
(polylines with M values), spots (points with Z), clusters (multipoints) and nulls (a Null
shape between polygons), each written by pyshp; and shapefile_reference.zyth with pyshp's
reading: shapes as GeoJSON (its __geo_interface__, rings grouped into polygons with holes),
records, fields and bounding boxes.
"""
import json, math, os
import shapefile

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "shp")
os.makedirs(D, exist_ok=True)

def circle(lon, lat, r, n=24, ccw=False):
    pts = [[round(lon + r * math.cos(2 * math.pi * i / n) / math.cos(math.radians(lat)), 7), round(lat + r * math.sin(2 * math.pi * i / n), 7)] for i in range(n)]
    if not ccw:
        pts.reverse()  # clockwise: an outer ring
    return pts + [pts[0]]

# airspace polygons: rings clockwise (outer) and counter-clockwise (holes)
w = shapefile.Writer(os.path.join(D, "airspace"), shapeType=shapefile.POLYGON, encoding="utf-8")
w.field("NAME", "C", 40)
w.field("CLASS", "C", 1)
w.field("LOWER_FT", "N", 6, 0)
w.field("UPPER_FT", "N", 6, 0)
w.field("AREA_KM2", "F", 12, 3)
w.field("ACTIVE", "L")
w.field("EFFECTIVE", "D")
w.poly([circle(-97.0, 32.9, 0.5), circle(-97.0, 32.9, 0.2, ccw=True)])
w.record("Invented Bravo outer shelf", "B", 3000, 10000, 4321.5, True, "20261126")
w.poly([circle(-97.0, 32.9, 0.2)])
w.record("Invented Bravo core", "B", 0, 10000, 512.25, True, "20261126")
w.poly([circle(-90.5, 38.6, 0.15), circle(-90.0, 38.7, 0.08)])
w.record("Zürich-like Charlie, two parts", "C", 0, 4000, None, False, "20261029")
w.poly([circle(-122.3, 47.5, 0.07)])
w.record("Délta Øne", "D", 0, 2500, 98.0, None, "")
w.close()
with open(os.path.join(D, "airspace.cpg"), "w") as f:
    f.write("UTF-8")
with open(os.path.join(D, "airspace.prj"), "w") as f:
    f.write('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')

w = shapefile.Writer(os.path.join(D, "routes"), shapeType=shapefile.POLYLINEM)
w.field("ID", "N", 4, 0)
w.field("NAME", "C", 20)
w.linem([[[-100.0, 40.0, 0.0], [-99.0, 40.5, 10.5], [-98.0, 40.2, 20.25]], [[-97.0, 39.0, 30.0], [-96.5, 39.5, 31.5]]])
w.record(1, "invented route one")
w.linem([[[10.0, 50.0, 1.0], [11.0, 51.0, 2.0]]])
w.record(2, "two")
w.close()

w = shapefile.Writer(os.path.join(D, "spots"), shapeType=shapefile.POINTZ)
w.field("NAME", "C", 20)
w.field("ELEV_M", "F", 10, 2)
w.pointz(-118.29, 36.58, 4421.0)
w.record("invented peak", 4421.0)
w.pointz(-116.77, 36.23, -85.5)
w.record("invented basin", -85.5)
w.close()

w = shapefile.Writer(os.path.join(D, "clusters"), shapeType=shapefile.MULTIPOINT)
w.field("N", "N", 3, 0)
w.multipoint([[1.0, 2.0], [3.5, -4.25], [100.0, 0.5]])
w.record(3)
w.close()

w = shapefile.Writer(os.path.join(D, "nulls"), shapeType=shapefile.POLYGON)
w.field("K", "C", 5)
w.poly([circle(0.0, 0.0, 1.0, n=8)])
w.record("a")
w.null()
w.record("none")
w.poly([circle(5.0, 5.0, 1.0, n=6)])
w.record("c")
w.close()

ref = {}
for name in ["airspace", "routes", "spots", "clusters", "nulls"]:
    r = shapefile.Reader(os.path.join(D, name), encoding="utf-8")
    shapes = []
    for s in r.shapes():
        g = s.__geo_interface__ if s.shapeType != 0 else None
        shapes.append({"type": s.shapeType, "geo": g, "points": [list(p) for p in s.points], "parts": list(getattr(s, "parts", [])),
                       "z": list(getattr(s, "z", [])), "m": [None if v is None else v for v in getattr(s, "m", [])]})
    recs = []
    for rec in r.records():
        d = rec.as_dict()
        recs.append({k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in d.items()})
    ref[name] = {"type": r.shapeType, "bbox": list(r.bbox), "count": len(r), "shapes": shapes, "records": recs,
                 "fields": [[f[0], f[1], f[2], f[3]] for f in r.fields[1:]]}
    r.close()

with open(os.path.join(HERE, "shapefile_reference.zyth"), "w") as f:
    f.write("// Made by make_shapefile.py from pyshp 3: do not edit.\n")
    f.write('pub const SHAPEFILE: str = r"""' + json.dumps(ref, separators=(",", ":"), ensure_ascii=False) + '"""\n')
print({k: v["count"] for k, v in ref.items()})
