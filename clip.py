#!/usr/bin/env python3
"""
Record a clip on the Jetson with SPOKEN cues on this PC, so you know exactly
when it is recording without watching the screen.

  python3 ~/clip.py fail_dark
  python3 ~/clip.py fail_occlusion_gap --cue 12 "step out to the side"
  python3 ~/clip.py demo_walk --seconds 25 --cue 10 "turn around and walk back"

Saves ~/clips/NAME.mp4 and NAME.csv on the Jetson, then copies both here.
"""
import argparse, os, re, subprocess, sys, time

def say(text):
    subprocess.Popen(["spd-say", "-r", "-10", text],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--seconds", type=int, default=20)
ap.add_argument("--countdown", type=int, default=15)
ap.add_argument("--max-depth", type=float, default=None, help="metres; e.g. 60 for max-range clips")
ap.add_argument("--flip", default="OFF", choices=["ON", "OFF"], help="ON when the camera is mounted upside down")
ap.add_argument("--cue", nargs=2, action="append", metavar=("SEC", "WORDS"),
                default=[], help="speak WORDS this many seconds into the recording")
args = ap.parse_args()
cues = sorted((float(s), w) for s, w in args.cue)

remote = (f"mkdir -p ~/clips && cd ~ && python3 ~/zed_detect_range.py --headless "
          f"--countdown {args.countdown} --seconds {args.seconds} "
          f"--preview ~/clips/{args.name}.mp4 --csv ~/clips/{args.name}.csv" + f" --flip {args.flip}" + (f" --max-depth {args.max_depth}" if args.max_depth else ""))
say("Starting up. Stay out of view.")
p = subprocess.Popen(["ssh", "-tt", "zedbox", remote], stdout=subprocess.PIPE)

buf, rec_t0, said, cue_i, done_said = b"", None, set(), 0, False
fd = p.stdout.fileno()
os.set_blocking(fd, False)
while True:
    try:
        chunk = os.read(fd, 4096)
    except BlockingIOError:
        chunk = None
    if chunk:
        sys.stdout.buffer.write(chunk); sys.stdout.flush()
        buf = (buf + chunk)[-4000:]
        text = buf.decode(errors="ignore")
        m = re.findall(r"recording starts in\s+(\d+) s", text)
        if m:
            s = int(m[-1])
            if s == args.countdown and "pos" not in said:
                said.add("pos"); say(f"Get in position. Recording in {s} seconds.")
            elif s in (3, 2, 1) and s not in said:
                said.add(s); say(str(s))
        if "RECORDING" in text and rec_t0 is None:
            rec_t0 = time.time(); say("Recording.")
    elif chunk == b"" :           # ssh closed
        break
    if rec_t0 is not None:
        el = time.time() - rec_t0
        while cue_i < len(cues) and el >= cues[cue_i][0]:
            say(cues[cue_i][1]); cue_i += 1
        if el >= args.seconds and not done_said:
            done_said = True; say("Done. You can move.")
    if p.poll() is not None and not chunk:
        break
    time.sleep(0.05)

if not done_said:
    say("Recording finished." if rec_t0 else "Something went wrong. Check the screen.")
os.makedirs(os.path.expanduser("~/clips"), exist_ok=True)
r = subprocess.run(["scp", "-q", f"zedbox:~/clips/{args.name}.*", os.path.expanduser("~/clips/")])
print(f"\ncopied to ~/clips/{args.name}.mp4 / .csv" if r.returncode == 0 else "\ncopy back failed")
