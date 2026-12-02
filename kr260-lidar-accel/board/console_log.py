"""Append everything the KR260 prints on its serial console to a log file (stdlib only).

  python3 board/console_log.py board/console_YYYY-MM-DD.log [--port PATH]

Opens the port non-blocking (no wait for carrier detect), 115200 8N1 raw, read-only: it never
writes to the console, so it cannot interfere with a login prompt or a running shell.
"""
import argparse
import os
import select
import termios
import time

PORT = "/dev/serial/by-id/usb-Xilinx_KR_Carrier_Card_XFL1AKMQEM1L-if01-port0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--port", default=PORT)
    a = ap.parse_args()
    fd = os.open(a.port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    t = termios.tcgetattr(fd)
    t[0] = 0                                               # iflag: raw
    t[1] = 0                                               # oflag
    t[2] = termios.CS8 | termios.CREAD | termios.CLOCAL    # cflag: 8N1, ignore modem lines
    t[3] = 0                                               # lflag: no echo, non-canonical
    t[4] = t[5] = termios.B115200
    termios.tcsetattr(fd, termios.TCSANOW, t)
    with open(a.log, "ab", buffering=0) as log:
        log.write(f"\n== console capture started {time.strftime('%Y-%m-%d %H:%M:%S %Z')}\n".encode())
        while True:
            r, _, _ = select.select([fd], [], [], 5.0)
            if r:
                data = os.read(fd, 4096)
                if data:
                    log.write(data)


if __name__ == "__main__":
    main()
