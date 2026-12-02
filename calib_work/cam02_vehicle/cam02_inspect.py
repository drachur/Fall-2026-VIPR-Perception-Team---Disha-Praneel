#!/usr/bin/env python3
"""
cam02 inspect (Baodian): prints the format of every file the cam02 overlay needs,
plus a quick cam02 error summary from the joint fit. Read-only.
Run:  python3 cam02_inspect.py      (then photo the whole output)
"""
import os, json, csv, glob
import numpy as np

VT = os.path.expanduser("~/calib_work/vehicle_target")

def short(v, n=120):
    s = json.dumps(v) if not isinstance(v, str) else v
    return s if len(s) <= n else s[:n] + " ..."

print("== calib_1019.json ==")
try:
    d = json.load(open(os.path.join(VT, "calib_1019.json")))
    print("top keys:", list(d)[:20])
    cam = d.get("cam02") or (d.get("cameras", {}) or {}).get("cam02")
    for k, v in (cam or {}).items():
        print(f"  cam02.{k}: {short(v)}")
    for k, v in d.items():
        if not isinstance(v, dict):
            print(f"  {k}: {short(v)}")
except Exception as e:
    print("  ERROR", e)

print("\n== track_1019_full.npz ==")
try:
    z = np.load(os.path.join(VT, "track_1019_full.npz"), allow_pickle=True)
    for k in z.files:
        a = z[k]
        print(f"  {k}: shape {a.shape} dtype {a.dtype} first {a.ravel()[:3]}")
except Exception as e:
    print("  ERROR", e)

print("\n== grid_map.json ==")
try:
    print(" ", short(json.load(open(os.path.join(VT, "grid_map.json"))), 600))
except Exception as e:
    print("  ERROR", e)

for name in ["clicks_1019.csv", "calib_1019_residuals.csv", "ground_points.csv"]:
    print(f"\n== {name} ==")
    try:
        rows = list(csv.reader(open(os.path.join(VT, name))))
        print("  header:", rows[0]); print("  row 1 :", rows[1] if len(rows) > 1 else None)
        print("  rows  :", len(rows) - 1)
    except Exception as e:
        print("  ERROR", e)

print("\n== car_frames/cam02 ==")
fs = sorted(glob.glob(os.path.join(VT, "car_frames", "cam02", "*")))
print(f"  {len(fs)} files, e.g.", [os.path.basename(f) for f in fs[:3]])

print("\n== cam02 errors in residuals ==")
try:
    rows = list(csv.DictReader(open(os.path.join(VT, "calib_1019_residuals.csv"))))
    camk = next(k for k in rows[0] if "cam" in k.lower())
    errk = [k for k in rows[0] if "err" in k.lower()]
    r2 = [r for r in rows if r[camk] == "cam02"]
    print(f"  cam02 rows: {len(r2)}  error columns: {errk}")
    for k in errk:
        v = np.array([float(r[k]) for r in r2 if r[k] not in ("", "nan")])
        if len(v):
            print(f"  {k}: median {np.median(v):.3f}  max {v.max():.3f}")
except Exception as e:
    print("  ERROR", e)
