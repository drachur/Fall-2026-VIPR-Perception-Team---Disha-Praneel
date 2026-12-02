#!/usr/bin/env python3
"""Run a command on the KR260 over its USB-UART console (an already logged-in shell) and print output.

Usage:  python3 board/serial_exec.py 'uname -a'
        python3 board/serial_exec.py --script board/collect_board_info.sh > board/info.txt

Never sends credentials: if the console is at a login prompt it exits with code 2.
Stdlib only (no pyserial needed). Close any `screen` session on the port first.
"""
import argparse, os, re, select, sys, termios, time, uuid, base64

DEFAULT = "/dev/serial/by-id/usb-Xilinx_KR_Carrier_Card_XFL1AKMQEM1L-if01-port0"


def open_port(dev):
    fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    a = termios.tcgetattr(fd)
    a[0] = 0; a[1] = 0; a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL; a[3] = 0
    a[4] = a[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, a)
    termios.tcflush(fd, termios.TCIOFLUSH)
    return fd


def read_until(fd, pattern, timeout):
    buf, end = b"", time.time() + timeout
    while time.time() < end:
        r, _, _ = select.select([fd], [], [], 0.2)
        if r:
            try:
                buf += os.read(fd, 65536)
            except BlockingIOError:
                pass
            if re.search(pattern, buf):
                return buf, True
    return buf, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?")
    ap.add_argument("--script")
    ap.add_argument("--dev", default=DEFAULT)
    ap.add_argument("--timeout", type=float, default=60)
    a = ap.parse_args()
    fd = open_port(a.dev)
    os.write(fd, b"\r")
    buf, _ = read_until(fd, rb"(login: |[$#] )\s*$", 4)
    if re.search(rb"login: \s*$", buf):
        print("console is at a login prompt; log in first", file=sys.stderr); sys.exit(2)
    if a.script:
        payload = base64.b64encode(open(a.script, "rb").read()).decode()
        cmd = f"echo {payload} | base64 -d | bash"
    else:
        cmd = a.command
    tag = uuid.uuid4().hex[:8]
    # stty -echo keeps our command out of the capture; markers delimit the output
    os.write(fd, f"stty -echo; echo B{tag}; {cmd}; echo E{tag}:$?; stty echo\r".encode())
    buf, ok = read_until(fd, rf"E{tag}:\d+".encode(), a.timeout)
    os.close(fd)
    text = buf.decode(errors="replace").replace("\r", "")
    m = re.search(rf"B{tag}\n(.*)E{tag}:(\d+)", text, re.S)
    if not m:
        print(text, file=sys.stderr); print("timed out / markers not found", file=sys.stderr); sys.exit(3)
    sys.stdout.write(m.group(1)); sys.exit(int(m.group(2)))


if __name__ == "__main__":
    main()
