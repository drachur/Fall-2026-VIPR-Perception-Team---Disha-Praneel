#!/usr/bin/env python3
"""Does retrieving depth at reduced resolution fix the throughput problem?"""
import time, numpy as np, pyzed.sl as sl

MODES  = ["NEURAL", "NEURAL_LIGHT", "PERFORMANCE"]
SCALES = [(1920,1200,"full"), (1280,800,"2/3"), (960,600,"half"), (640,400,"1/3")]
FRAMES, WARMUP = 25, 8

print(f"{'depth mode':<14}{'retrieve res':<16}{'FPS':>7}{'grab':>8}{'retr':>8}{'lat':>8}{'valid%':>9}")
print("-"*70)

for mode in MODES:
    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD1200
    init.camera_fps = 30
    init.depth_mode = getattr(sl.DEPTH_MODE, mode)
    init.coordinate_units = sl.UNIT.METER
    init.camera_image_flip = sl.FLIP_MODE.OFF
    init.depth_minimum_distance = 0.3
    init.depth_maximum_distance = 25.0
    init.sdk_verbose = 0
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        print(f"{mode}: open failed"); continue
    rt = sl.RuntimeParameters()
    if hasattr(rt, "measure3D_reference_frame"):
        rt.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA
    L, P = sl.Mat(), sl.Mat()

    for w,h,label in SCALES:
        res = sl.Resolution(w,h)
        for _ in range(WARMUP): cam.grab(rt)
        g,r,lat,vf,n = [],[],[],[],0
        t0=time.time()
        for _ in range(FRAMES):
            a=time.time()
            if cam.grab(rt)!=sl.ERROR_CODE.SUCCESS: continue
            b=time.time()
            cam.retrieve_image(L, sl.VIEW.LEFT, sl.MEM.CPU, res)
            cam.retrieve_measure(P, sl.MEASURE.XYZRGBA, sl.MEM.CPU, res)
            c=time.time()
            ti=cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds()
            tn=cam.get_timestamp(sl.TIME_REFERENCE.CURRENT).get_milliseconds()
            lat.append(tn-ti); g.append((b-a)*1e3); r.append((c-b)*1e3)
            z=P.get_data()[:,:,2]
            vf.append(float(np.isfinite(z).mean())); n+=1
        el=time.time()-t0
        print(f"{mode:<14}{f'{w}x{h} ({label})':<16}{n/el:>7.2f}{np.mean(g):>8.1f}"
              f"{np.mean(r):>8.1f}{np.mean(lat):>8.1f}{np.mean(vf)*100:>9.1f}")
    cam.close()
    print()
