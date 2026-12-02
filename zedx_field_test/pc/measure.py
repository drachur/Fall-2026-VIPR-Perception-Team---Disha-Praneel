#!/usr/bin/env python3
"""
One tile measurement with SPOKEN cues. Runs zed_measure.py on the Jetson.

  python3 ~/measure.py --tiles 6 --direct-in 70.25      # tape, bench edge under lens -> belt buckle

Appends a row to ~/measurements.csv on the Jetson; reads the error out loud.
"""
import argparse, os, re, subprocess, sys, time

def say(t, wait=False):
    p = subprocess.Popen(["spd-say", "-r", "-10", t], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait: p.wait()

ap = argparse.ArgumentParser()
ap.add_argument("--tiles", type=int, required=True, help="seam to stand on (for the spoken cue + note)")
ap.add_argument("--direct-in", type=float, help="tape from bench edge under the lens to belt buckle, inches")
ap.add_argument("--horiz-in", type=float)
ap.add_argument("--lens-h-in", type=float)
ap.add_argument("--torso-h-in", type=float)
ap.add_argument("--seconds", type=int, default=12)
ap.add_argument("--countdown", type=int, default=15)
ap.add_argument("--flip", default="OFF", choices=["ON", "OFF"], help="ON when the camera is mounted upside down")
ap.add_argument("--note", default="")
ap.add_argument("--no-self-calib", action="store_true")
a = ap.parse_args()

note = f"tiles {a.tiles}" + (f", {a.note}" if a.note else "") + (", self-calib off" if a.no_self_calib else "")
if a.direct_in is not None:
    gt = f"--direct-in {a.direct_in}"
    note += ", tape to buckle"
elif None not in (a.horiz_in, a.lens_h_in, a.torso_h_in):
    gt = f"--horiz-in {a.horiz_in} --lens-h-in {a.lens_h_in} --torso-h-in {a.torso_h_in}"
else:
    ap.error("give --direct-in (preferred), or all of --horiz-in/--lens-h-in/--torso-h-in")
remote = (f"cd ~ && python3 ~/zed_measure.py {gt} --seconds {a.seconds} --countdown {a.countdown} "
          f"--note '{note}' --save-clip" + (" --no-self-calib" if a.no_self_calib else "") + f" --flip {a.flip}")
say("Warming up. Stay out of view.")
p = subprocess.Popen(["ssh", "-tt", "zedbox", remote], stdout=subprocess.PIPE)
fd = p.stdout.fileno(); os.set_blocking(fd, False)
buf, said, t0, done = b"", set(), None, False
while True:
    try: chunk = os.read(fd, 4096)
    except BlockingIOError: chunk = None
    if chunk:
        sys.stdout.buffer.write(chunk); sys.stdout.flush()
        buf = (buf + chunk)[-6000:]; text = buf.decode(errors="ignore")
        m = re.findall(r"capture starts in\s+(\d+) s", text)
        if m:
            s = int(m[-1])
            if s == a.countdown and "pos" not in said:
                said.add("pos"); say(f"Get in position. Toes on seam {a.tiles}. Face the camera.")
            elif s in (3, 2, 1) and s not in said:
                said.add(s); say(str(s))
        if "CAPTURING" in text and t0 is None:
            t0 = time.time(); say("Measuring. Hold still.")
        if "Jetson clock reads" in text and "clock" not in said:
            said.add("clock"); say("The Jetson clock is wrong. Check the screen.")
    elif chunk == b"":
        break
    if t0 and not done and time.time() - t0 >= a.seconds:
        done = True; say("Done. You can move.")
    if p.poll() is not None and not chunk: break
    time.sleep(0.05)

text = buf.decode(errors="ignore")
m = re.search(r"ERROR\s+([+-]\d+\.\d+) m\s+\(([+-]\d+\.\d+)%\)", text)
if m:
    cm = float(m.group(1)) * 100
    word = "over" if cm > 0 else "under"
    say(f"Error {abs(cm):.0f} centimetres {word}." if abs(cm) >= 1 else "Error under one centimetre.", wait=True)
elif "NO person DETECTED" in text:
    say("No person detected. Nothing was logged.", wait=True)
else:
    say("Something went wrong. Check the screen.", wait=True)
