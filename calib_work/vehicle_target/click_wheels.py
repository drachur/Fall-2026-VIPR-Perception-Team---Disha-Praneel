#!/usr/bin/env python3
"""
Click the Mustang's wheel contact points in the roadside frames.

Run from ~/calib_work/vehicle_target (in ~/calib_env), after extract_car_frames.py:
    python3 click_wheels.py

What to click: the point where each VISIBLE tire touches the road, at the middle of the tire
(bottom-center of the tire, where rubber meets asphalt). Skip any wheel you can't clearly see.

Wheels are named from the CAR's point of view (sitting in the driver's seat, facing forward):
    1 = FL  front left (driver side)      2 = FR  front right (passenger side)
    3 = RL  rear left  (driver side)      4 = RR  rear right  (passenger side)

Keys:
    1 2 3 4        choose which wheel the next click is
    left click     place that wheel (clicking again moves it); then it jumps to the next unplaced wheel
    right click    delete the nearest point
    u              undo the last point on this frame
    n or space     next frame          b   previous frame
    s              skip frame (car hidden / no wheel contact visible)
    q or Esc       save and quit (progress is also saved after every click; rerun to resume)

The magnifier in the corner shows 5x around the cursor; put the crosshair on the contact point.
Saves clicks to clicks_1019.csv: file, camera, pass, video_t, label, u, v (pixels in the 1920x1080 square).
"""
import csv, sys
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "car_frames"
INDEX = FRAMES / "index.csv"
CLICKS = HERE / "clicks_1019.csv"
LABELS = ["FL", "FR", "RL", "RR"]
COLORS = {"FL": (0, 255, 255), "FR": (255, 0, 255), "RL": (0, 165, 255), "RR": (255, 255, 0)}  # BGR
WIN = "click wheels"
MAG_HALF, MAG_ZOOM = 30, 5   # magnifier shows a 60x60 px patch at 5x

def load_clicks():
    pts, skipped = {}, set()
    if CLICKS.exists():
        for r in csv.DictReader(open(CLICKS)):
            if r["label"] == "SKIP":
                skipped.add(r["file"])
            else:
                pts.setdefault(r["file"], {})[r["label"]] = (float(r["u"]), float(r["v"]))
    return pts, skipped

def save_clicks(frames, pts, skipped):
    tmp = CLICKS.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "camera", "pass", "video_t", "label", "u", "v"])
        for fr in frames:
            key = fr["file"]
            if key in skipped:
                w.writerow([key, fr["camera"], fr["pass"], fr["video_t"], "SKIP", "", ""])
            for lab in LABELS:
                if lab in pts.get(key, {}):
                    u, v = pts[key][lab]
                    w.writerow([key, fr["camera"], fr["pass"], fr["video_t"], lab, f"{u:.1f}", f"{v:.1f}"])
    tmp.replace(CLICKS)

class State:
    def __init__(self):
        self.cursor = None
        self.event = None   # ("L"|"R", x, y)

def on_mouse(ev, x, y, flags, st):
    st.cursor = (x, y)
    if ev == cv2.EVENT_LBUTTONDOWN:
        st.event = ("L", x, y)
    elif ev == cv2.EVENT_RBUTTONDOWN:
        st.event = ("R", x, y)

def render(img, fr, i, n, marks, active, cursor, skipped):
    out = img.copy()
    H, W = out.shape[:2]
    for lab, (u, v) in marks.items():
        p = (int(round(u)), int(round(v)))
        cv2.circle(out, p, 7, COLORS[lab], 2)
        cv2.drawMarker(out, p, COLORS[lab], cv2.MARKER_CROSS, 10, 1)
        cv2.putText(out, lab, (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[lab], 2)
    # header
    cv2.rectangle(out, (0, 0), (W, 64), (0, 0, 0), -1)
    status = "SKIPPED" if fr["file"] in skipped else f"{len(marks)} wheel(s) placed"
    cv2.putText(out, f"[{i+1}/{n}] {fr['camera']}  pass {fr['pass']}  t={float(fr['video_t']):.3f} s  "
                     f"({fr['eastern_time']})   {status}",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(out, f"next click: {active}  |  1 FL  2 FR  3 RL  4 RR  |  R-click delete  u undo  "
                     f"n/space next  b back  s skip  q quit",
                (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS[active], 2)
    # magnifier, placed in the corner away from the cursor
    if cursor is not None:
        x, y = cursor
        pad = cv2.copyMakeBorder(img, MAG_HALF, MAG_HALF, MAG_HALF, MAG_HALF, cv2.BORDER_CONSTANT)
        patch = pad[y:y + 2 * MAG_HALF, x:x + 2 * MAG_HALF]
        if patch.shape[:2] == (2 * MAG_HALF, 2 * MAG_HALF):
            big = cv2.resize(patch, None, fx=MAG_ZOOM, fy=MAG_ZOOM, interpolation=cv2.INTER_NEAREST)
            s = big.shape[0]
            c = s // 2
            cv2.line(big, (c, 0), (c, s), (0, 0, 255), 1)
            cv2.line(big, (0, c), (s, c), (0, 0, 255), 1)
            cv2.rectangle(big, (0, 0), (s - 1, s - 1), (255, 255, 255), 2)
            ox = 10 if x > W // 2 else W - s - 10
            out[74:74 + s, ox:ox + s] = big
    return out

def main():
    if not INDEX.exists():
        sys.exit("car_frames/index.csv not found. Run extract_car_frames.py first.")
    frames = list(csv.DictReader(open(INDEX)))
    pts, skipped = load_clicks()
    # resume at the first frame with no clicks and not skipped
    i = next((k for k, fr in enumerate(frames) if fr["file"] not in pts and fr["file"] not in skipped), 0)
    print(__doc__)
    print(f"{len(frames)} frames; starting at frame {i+1}.")

    st = State()
    flags = cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | getattr(cv2, "WINDOW_GUI_NORMAL", 0)
    cv2.namedWindow(WIN, flags)
    cv2.resizeWindow(WIN, 1600, 900)
    cv2.setMouseCallback(WIN, on_mouse, st)

    cache_key, img = None, None
    active = "FL"
    history = []   # (file, label, previous value or None) for undo
    while True:
        fr = frames[i]
        key = fr["file"]
        if cache_key != key:
            img = cv2.imread(str(FRAMES / key))
            if img is None:
                sys.exit(f"Could not read {FRAMES / key}")
            cache_key = key
        marks = pts.get(key, {})

        if st.event:
            kind, x, y = st.event
            st.event = None
            if kind == "L":
                history.append((key, active, marks.get(active)))
                pts.setdefault(key, {})[active] = (float(x), float(y))
                skipped.discard(key)
                placed = pts[key]
                active = next((l for l in LABELS[LABELS.index(active) + 1:] + LABELS[:LABELS.index(active)]
                               if l not in placed), active)
            elif kind == "R" and marks:
                lab = min(marks, key=lambda l: (marks[l][0] - x) ** 2 + (marks[l][1] - y) ** 2)
                if (marks[lab][0] - x) ** 2 + (marks[lab][1] - y) ** 2 < 40 ** 2:
                    history.append((key, lab, marks[lab]))
                    del marks[lab]
            save_clicks(frames, pts, skipped)

        cv2.imshow(WIN, render(img, fr, i, len(frames), pts.get(key, {}), active, st.cursor, skipped))
        k = cv2.waitKey(20) & 0xFF
        if k == 255:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:   # window closed with the X
                break
            continue
        if k in (ord("q"), 27):
            break
        elif k in (ord("1"), ord("2"), ord("3"), ord("4")):
            active = LABELS[k - ord("1")]
        elif k in (ord("n"), ord(" ")):
            i = min(i + 1, len(frames) - 1)
            active = "FL"
        elif k == ord("b"):
            i = max(i - 1, 0)
            active = "FL"
        elif k == ord("s"):
            skipped.add(key)
            pts.pop(key, None)
            save_clicks(frames, pts, skipped)
            i = min(i + 1, len(frames) - 1)
            active = "FL"
        elif k == ord("u"):
            for h in range(len(history) - 1, -1, -1):
                f, lab, prev = history[h]
                if f == key:
                    history.pop(h)
                    if prev is None:
                        pts.get(key, {}).pop(lab, None)
                    else:
                        pts.setdefault(key, {})[lab] = prev
                    save_clicks(frames, pts, skipped)
                    break

    save_clicks(frames, pts, skipped)
    cv2.destroyAllWindows()
    n_pts = sum(len(v) for v in pts.values())
    print(f"Saved {n_pts} wheel points on {len(pts)} frames ({len(skipped)} skipped) to {CLICKS}")

if __name__ == "__main__":
    main()
