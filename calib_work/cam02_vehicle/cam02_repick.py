#!/usr/bin/env python3
"""
cam02 re-pick (Baodian).

Finding: cam02 was aimed differently in the Nov 2025 stills than in the Oct 19 video,
so the ground points' PIXEL positions are wrong for the video (their MAP positions are fine).
This tool re-clicks each cam02 ground point on an Oct 19 video frame.

Windows:
  "cam02 Oct 19 video"  : click here (left click = place the current point)
  "reference (4K still)": shows where each point was picked before (current one in yellow)

Keys (in the video window):
  left click  place current point, go to next
  s           skip current point (not visible / not sure)
  b           back to previous point
  [ / ]       previous / next background frame (if the car or a person hides a point)
  q           save and quit
Output: ~/calib_work/cam02_vehicle/cam02_points_oct19.csv
        (id, u_grid, v_grid, lat, lon; pixels in the 1920x1080 grid square)
Reads only from vehicle_target/; never modifies it.
"""
import csv, glob, os, sys
import cv2, numpy as np

HOME = os.path.expanduser("~/calib_work")
VT = os.path.join(HOME, "vehicle_target")
OUT_DIR = os.path.join(HOME, "cam02_vehicle")
OUT = os.path.join(OUT_DIR, "cam02_points_oct19.csv")
CAM = "cam02"

def load_points(path):
    rows = list(csv.DictReader(open(path)))
    latlon = {}
    for r in rows:
        if r.get("lat") and r.get("lon"):
            latlon[r["id"]] = (float(r["lat"]), float(r["lon"]))
    img = [r for r in rows if r.get("kind") == "img" and r.get("cam") == CAM and not r["id"].endswith("T")]
    pts = []
    for r in img:
        if r["id"] in latlon:
            pts.append(dict(id=r["id"], u4k=float(r["u"]), v4k=float(r["v"]), lat=latlon[r["id"]][0], lon=latlon[r["id"]][1]))
        else:
            print(f"  note: {r['id']} has no map position, skipped")
    return pts

def save(pts, clicks):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "u_grid", "v_grid", "lat", "lon"])
        for p in pts:
            if p["id"] in clicks:
                u, v = clicks[p["id"]]
                w.writerow([p["id"], f"{u:.1f}", f"{v:.1f}", f"{p['lat']:.8f}", f"{p['lon']:.8f}"])
    print(f"saved {len(clicks)} points to {OUT}")

def main():
    pts = load_points(os.path.join(VT, "ground_points.csv"))
    if not pts:
        sys.exit("No cam02 points with map positions found")
    frames = sorted(glob.glob(os.path.join(VT, "car_frames", CAM, "*.jpg")))
    still = cv2.imread(os.path.join(HOME, "frames", f"{CAM}.jpg"))
    if not frames or still is None:
        sys.exit("Missing car_frames/cam02/*.jpg or frames/cam02.jpg")
    clicks = {}
    if os.path.exists(OUT):                      # resume
        for r in csv.DictReader(open(OUT)):
            clicks[r["id"]] = (float(r["u_grid"]), float(r["v_grid"]))
        print(f"resuming with {len(clicks)} saved points")
    state = dict(i=0, f=0)
    while state["i"] < len(pts) and pts[state["i"]]["id"] in clicks:
        state["i"] += 1

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and state["i"] < len(pts):
            clicks[pts[state["i"]]["id"]] = (float(x), float(y))
            save(pts, clicks)
            state["i"] += 1

    cv2.namedWindow("cam02 Oct 19 video", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("cam02 Oct 19 video", 1440, 810)
    cv2.namedWindow("reference (4K still)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("reference (4K still)", 720, 405)
    cv2.setMouseCallback("cam02 Oct 19 video", on_mouse)

    while True:
        img = cv2.imread(frames[state["f"]])
        for pid, (u, v) in clicks.items():
            cv2.drawMarker(img, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, pid, (int(u) + 8, int(v) - 8), 0, 0.7, (0, 255, 0), 2)
        cur = pts[state["i"]]["id"] if state["i"] < len(pts) else "DONE - press q"
        cv2.rectangle(img, (0, 0), (1920, 50), (0, 0, 0), -1)
        cv2.putText(img, f"Click: {cur}   [{state['i']+1}/{len(pts)}]   s=skip b=back [ ]=frame q=save+quit   "
                    f"frame {os.path.basename(frames[state['f']])}", (12, 35), 0, 0.8, (0, 255, 255), 2)
        ref = still.copy()
        for k, p in enumerate(pts):
            col = (0, 255, 255) if k == state["i"] else (0, 0, 255)
            cv2.circle(ref, (int(p["u4k"]), int(p["v4k"])), 22, col, 5)
            cv2.putText(ref, p["id"], (int(p["u4k"]) + 26, int(p["v4k"])), 0, 1.8, col, 4)
        cv2.imshow("cam02 Oct 19 video", img)
        cv2.imshow("reference (4K still)", ref)
        k = cv2.waitKey(50) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("s") and state["i"] < len(pts):
            state["i"] += 1
        elif k == ord("b") and state["i"] > 0:
            state["i"] -= 1
            clicks.pop(pts[state["i"]]["id"], None); save(pts, clicks)
        elif k == ord("]"):
            state["f"] = min(state["f"] + 1, len(frames) - 1)
        elif k == ord("["):
            state["f"] = max(state["f"] - 1, 0)
    save(pts, clicks)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
