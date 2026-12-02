#!/usr/bin/env python3
"""
Static scene => a trustworthy depth pixel should barely move frame to frame.
Fabricated depth on textureless regions flickers. This separates the two.
"""
import numpy as np, pyzed.sl as sl

MODES = ["NEURAL","NEURAL_LIGHT","ULTRA","PERFORMANCE","QUALITY"]
W,H,N,WARM = 960,600,25,8

def run(mode):
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD1200
    init.camera_fps = 30
    init.depth_mode = getattr(sl.DEPTH_MODE, mode)
    init.coordinate_units = sl.UNIT.METER
    init.camera_image_flip = sl.FLIP_MODE.OFF
    init.depth_minimum_distance = 0.3; init.depth_maximum_distance = 25.0
    init.sdk_verbose = 0
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS: return None
    rt = sl.RuntimeParameters()
    if hasattr(rt,"measure3D_reference_frame"):
        rt.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA
    P = sl.Mat(); res = sl.Resolution(W,H)
    for _ in range(WARM): cam.grab(rt)
    stack=[]
    for _ in range(N):
        if cam.grab(rt)!=sl.ERROR_CODE.SUCCESS: continue
        cam.retrieve_measure(P, sl.MEASURE.XYZRGBA, sl.MEM.CPU, res)
        stack.append(P.get_data()[:,:,2].copy())
    cam.close()
    return np.stack(stack)                      # N x H x W

ref_valid = None
print(f"{'mode':<14}{'valid%':>8}{'stable%':>9}{'med sd':>9}{'p90 sd':>9}   {'extra-pixel sd vs NEURAL'}")
print("-"*86)

for m in MODES:
    z = run(m)
    if z is None: print(f"{m}: open failed"); continue
    fin = np.isfinite(z)
    allvalid = fin.all(axis=0)                   # valid in every frame
    sd = np.full(allvalid.shape, np.nan, np.float32)
    if allvalid.any():
        sd[allvalid] = z[:,allvalid].std(axis=0)
    med = np.nanmedian(sd) if allvalid.any() else float("nan")
    p90 = np.nanpercentile(sd,90) if allvalid.any() else float("nan")
    # "stable" = present every frame AND sd under 2% of its own depth
    meanz = np.nanmean(np.where(fin, z, np.nan), axis=0)
    stable = allvalid & (sd < 0.02*np.abs(meanz))
    note = ""
    if m == "NEURAL":
        ref_valid = allvalid.copy()
    elif ref_valid is not None:
        extra = allvalid & ~ref_valid            # pixels this mode adds over NEURAL
        both  = allvalid &  ref_valid
        if extra.any() and both.any():
            note = (f"added {extra.mean()*100:4.1f}% of frame, "
                    f"their med sd={np.nanmedian(sd[extra]):.3f} m "
                    f"vs {np.nanmedian(sd[both]):.3f} m where NEURAL agrees")
    print(f"{m:<14}{fin.mean()*100:>7.1f}%{stable.mean()*100:>8.1f}%"
          f"{med:>9.3f}{p90:>9.3f}   {note}")
