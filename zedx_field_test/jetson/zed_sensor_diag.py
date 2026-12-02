#!/usr/bin/env python3
"""
Diagnose a ZED that produces noise instead of an image.
Separates: dark scene / bad exposure settings / failing sensor or GMSL link.
"""
import os, sys, time
from datetime import datetime
import numpy as np, cv2
import pyzed.sl as sl

OUT = os.path.expanduser(f"~/zed_diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
os.makedirs(OUT, exist_ok=True)

SETTINGS = ["BRIGHTNESS","CONTRAST","HUE","SATURATION","SHARPNESS","GAMMA",
            "GAIN","EXPOSURE","AEC_AGC","WHITEBALANCE_TEMPERATURE","WHITEBALANCE_AUTO",
            "EXPOSURE_TIME","ANALOG_GAIN","DIGITAL_GAIN","DENOISING","LED_STATUS"]

def get(cam, name):
    s = getattr(sl.VIDEO_SETTINGS, name, None)
    if s is None: return "n/a"
    try:
        r = cam.get_camera_settings(s)
        if isinstance(r, tuple):
            err, val = r[0], r[1]
            return val if str(err) == "SUCCESS" else f"<{err}>"
        return r
    except Exception as e:
        return f"<{type(e).__name__}>"

def put(cam, name, val):
    s = getattr(sl.VIDEO_SETTINGS, name, None)
    if s is None: return False
    try:
        cam.set_camera_settings(s, val); return True
    except Exception:
        return False

def stats(img_bgra):
    g = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2GRAY).astype(np.float32)
    blur = cv2.GaussianBlur(g,(9,9),0)
    return dict(mean=float(g.mean()), std=float(g.std()),
                noise=float((g-blur).std()), structure=float(blur.std()),
                satlo=float((g<5).mean()*100), sathi=float((g>250).mean()*100))

def line(tag, s):
    print(f"  {tag:<26} mean={s['mean']:6.1f} std={s['std']:6.1f} "
          f"noise={s['noise']:6.2f} structure={s['structure']:6.2f} "
          f"dark%={s['satlo']:5.1f} blown%={s['sathi']:5.1f}")

init = sl.InitParameters()
init.camera_resolution = sl.RESOLUTION.HD1200
init.camera_fps = 30
init.depth_mode = sl.DEPTH_MODE.NONE          # image only - fast
init.coordinate_units = sl.UNIT.METER
init.camera_image_flip = sl.FLIP_MODE.OFF     # raw orientation for diagnosis
init.sdk_verbose = 0

cam = sl.Camera()
st = cam.open(init)
if st != sl.ERROR_CODE.SUCCESS:
    print("open failed:", st); sys.exit(1)

print("=" * 78)
print("  CAMERA SETTINGS AS FOUND")
print("=" * 78)
for s in SETTINGS:
    print(f"  {s:<28} {get(cam,s)}")

rt = sl.RuntimeParameters()
L, R = sl.Mat(), sl.Mat()

print("\n" + "=" * 78)
print("  AUTO-EXPOSURE CONVERGENCE  (is AEC doing anything over 90 frames?)")
print("=" * 78)
put(cam, "AEC_AGC", 1)
for i in range(90):
    if cam.grab(rt) != sl.ERROR_CODE.SUCCESS: continue
    if i % 15 == 0 or i == 89:
        cam.retrieve_image(L, sl.VIEW.LEFT)
        s = stats(L.get_data())
        line(f"frame {i:>3} exp={get(cam,'EXPOSURE_TIME')} gain={get(cam,'ANALOG_GAIN')}", s)

print("\n" + "=" * 78)
print("  LEFT vs RIGHT  (differs => one sensor or one GMSL lane is bad)")
print("=" * 78)
cam.grab(rt)
cam.retrieve_image(L, sl.VIEW.LEFT_UNRECTIFIED)
cam.retrieve_image(R, sl.VIEW.RIGHT_UNRECTIFIED)
sl_, sr = stats(L.get_data()), stats(R.get_data())
line("LEFT  unrectified", sl_)
line("RIGHT unrectified", sr)
cv2.imwrite(f"{OUT}/raw_left.png",  cv2.cvtColor(L.get_data(), cv2.COLOR_BGRA2BGR))
cv2.imwrite(f"{OUT}/raw_right.png", cv2.cvtColor(R.get_data(), cv2.COLOR_BGRA2BGR))

print("\n" + "=" * 78)
print("  MANUAL EXPOSURE SWEEP  (forces AEC off; does the image respond at all?)")
print("=" * 78)
put(cam, "AEC_AGC", 0)
best = None
for exp, gain in [(1,0),(10,0),(30,0),(50,10),(80,30),(100,50),(100,100)]:
    put(cam, "EXPOSURE", exp)
    put(cam, "GAIN", gain)
    for _ in range(12): cam.grab(rt)          # let it settle
    cam.retrieve_image(L, sl.VIEW.LEFT)
    s = stats(L.get_data())
    line(f"EXPOSURE={exp:<3} GAIN={gain:<3}", s)
    cv2.imwrite(f"{OUT}/sweep_e{exp}_g{gain}.png",
                cv2.cvtColor(L.get_data(), cv2.COLOR_BGRA2BGR))
    if best is None or s["structure"] > best[1]["structure"]:
        best = ((exp, gain), s)

print(f"\n  most image structure at EXPOSURE={best[0][0]} GAIN={best[0][1]} "
      f"(structure={best[1]['structure']:.2f})")

# restore auto
put(cam, "AEC_AGC", 1)
cam.close()

print("\n" + "=" * 78)
print(f"  images in {OUT}")
print("=" * 78)
print("""
  READING THIS:
    structure < ~5   = no scene content at all, whatever the exposure
    structure > ~30  = a real image is there
    If structure stays flat across the whole sweep  -> no light path
       (shutter/cap, enclosure, or sensor/GMSL fault), not an exposure problem.
    If structure rises with exposure                -> it was just dark.
    If LEFT and RIGHT differ a lot                  -> one sensor/lane is bad.
""")
