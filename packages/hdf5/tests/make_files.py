"""Makes the hdf5 package's test files and their reference values (STATUS item 211).

Run with a Python that has NumPy, h5py and netCDF4: python make_files.py
Writes tests/data/*.h5 and *.nc (invented values, in the layouts this reader must handle:
the oldest format (superblock 0, version 1 object headers, symbol-table groups) and the
newest (superblock 3, version 2 object headers, dense links and attributes in fractal heaps
with v2 B-trees, fixed-array and single-chunk indexes), chunked data with shuffle, deflate
and Fletcher-32, compact and contiguous data, big-endian numbers, fixed and variable-length
strings; and a netCDF-4 file as netCDF-C writes it, with the packing attributes GOES files
use) and reference.zyth with what h5py and netCDF4 read back.
"""
import json, os
import numpy as np
import h5py, netCDF4

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
os.makedirs(D, exist_ok=True)
H, W = 37, 53
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
field = 1800.0 + 900.0 * np.sin(xx / 7.0) * np.cos(yy / 5.0) + 3.0 * xx

def vals(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    return [None if np.isnan(v) else float(v) for v in a]

ref = {}
# 1. the oldest format
p = os.path.join(D, "old.h5")
with h5py.File(p, "w", libver="earliest") as f:
    f.attrs["title"] = np.bytes_(b"invented field, oldest layout")
    f.attrs["count"] = np.int32(42)
    f.create_dataset("contiguous", data=field)
    f.create_dataset("chunked", data=np.round(field).astype(np.int16), chunks=(10, 16), shuffle=True, compression="gzip", compression_opts=4, fletcher32=True)
    f.create_dataset("big_endian", data=(np.round(field) * 1000).astype(">i4"), chunks=(37, 20), compression="gzip")
    sid = h5py.h5s.create_simple((4, 5))
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_layout(h5py.h5d.COMPACT)
    dsid = h5py.h5d.create(f.id, b"compact", h5py.h5t.STD_I8LE, sid, dcpl=dcpl)
    dsid.write(h5py.h5s.ALL, h5py.h5s.ALL, np.arange(-10, 10, dtype=np.int8).reshape(4, 5))
    f.create_dataset("scalar", data=np.float32(2.5))
    g = f.create_group("grp/sub")
    d = g.create_dataset("u8", data=(np.arange(H * W) % 256).astype(np.uint8).reshape(H, W))
    d.attrs["units"] = np.bytes_(b"counts")
    d.attrs["vlen"] = "a variable-length string"
    d.attrs["scale"] = np.array([0.25, 0.5], dtype=np.float32)
with h5py.File(p) as f:
    ref["old"] = {"contiguous": vals(f["contiguous"][...]), "chunked": vals(f["chunked"][...]), "big_endian": vals(f["big_endian"][...]),
                  "compact": vals(f["compact"][...]), "scalar": float(f["scalar"][()]), "u8": vals(f["grp/sub/u8"][...]),
                  "names": sorted(f.keys()), "sub": sorted(f["grp/sub"].keys())}

# 2. the newest format: dense links and attributes, fixed-array and single-chunk indexes
p = os.path.join(D, "new.h5")
with h5py.File(p, "w", libver="latest", track_order=True) as f:
    for i in range(20):
        f.create_dataset(f"v{i:02d}", data=np.arange(i + 1, dtype=np.float64) * 1.5)
    d = f.create_dataset("fixed_array", data=np.round(field).astype(np.uint16), chunks=(8, 8), shuffle=True, compression="gzip")
    for i in range(30):
        d.attrs[f"attr{i:02d}"] = np.float64(i) / 4.0
    d.attrs["note"] = np.bytes_(b"dense attributes")
    f.create_dataset("single_chunk", data=(field / 3.0).astype(np.float32), chunks=(H, W), compression="gzip")
    f.create_dataset("growing", data=np.arange(10.0), maxshape=(None,), chunks=(4,))
with h5py.File(p) as f:
    ref["new"] = {"fixed_array": vals(f["fixed_array"][...]), "single_chunk": vals(f["single_chunk"][...]), "names": sorted(f.keys()),
                  "v07": vals(f["v07"][...]), "attr17": float(f["fixed_array"].attrs["attr17"])}

# 3. netCDF-4 as netCDF-C writes it, packed as GOES files are
p = os.path.join(D, "packed.nc")
with netCDF4.Dataset(p, "w", format="NETCDF4") as n:
    n.title = "invented brightness temperatures"
    n.createDimension("y", H)
    n.createDimension("x", W)
    v = n.createVariable("CMI", "i2", ("y", "x"), zlib=True, shuffle=True, chunksizes=(16, 16), fill_value=np.int16(-1))
    v.set_auto_maskandscale(False)
    v.scale_factor = np.float32(0.06145332)
    v.add_offset = np.float32(89.62)
    v._Unsigned = "true"
    v.valid_range = np.array([0, 4095], dtype=np.int16)
    v.units = "K"
    counts = np.round((field / 3000.0) * 4095).astype(np.int64)
    counts[0, :5] = 65535          # the fill value as unsigned
    counts[1, :3] = 4500           # outside valid_range
    counts[2, 2] = 40000           # negative as int16, valid when unsigned? no: above 4095
    v[:] = counts.astype(np.uint16).view(np.int16)
    m = n.createVariable("temp", "f4", ("y", "x"))
    m.missing_value = np.float32(-999.0)
    t = (field / 10.0).astype(np.float32)
    t[5, 5] = -999.0
    m[:] = t
with netCDF4.Dataset(p) as n:
    ref["packed"] = {"CMI": vals(np.ma.filled(n["CMI"][:].astype(np.float64), np.nan)), "temp": vals(np.ma.filled(n["temp"][:].astype(np.float64), np.nan)), "title": n.title}

with open(os.path.join(HERE, "reference.zyth"), "w") as f:
    f.write("// Made by make_files.py from h5py and netCDF4: do not edit.\n")
    f.write('pub const REFERENCE: str = r"""' + json.dumps(ref, separators=(",", ":")) + '"""\n')
print({k: os.path.getsize(os.path.join(D, k)) for k in os.listdir(D)}, h5py.version.hdf5_version, netCDF4.__netcdf4libversion__)
