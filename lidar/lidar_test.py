"""RPLIDAR A1 sanity check: print info/health, grab one scan, save it as lidar_scan.png.

Usage:  python lidar_test.py [COMx]
If no port is given, the first USB-serial port found is used.
"""
import math
import sys
import time

import matplotlib
matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
from serial.tools import list_ports
from rplidar import RPLidar, RPLidarException

BAUD = 115200
WARMUP_SCANS = 5
MAX_ATTEMPTS = 3
OUT_FILE = "lidar_scan.png"


def find_port():
    ports = list(list_ports.comports())
    for p in ports:
        print(f"  found {p.device}: {p.description} [{p.hwid}]")
    usb = [p for p in ports if "USB" in (p.hwid or "")]
    if not usb:
        sys.exit("No USB serial port found. Check the adapter / driver in Device Manager.")
    return usb[0].device


def grab_scan(port):
    lidar = RPLidar(port, baudrate=BAUD, timeout=3)
    try:
        lidar.clean_input()
        print("Info:  ", lidar.get_info())
        status, code = lidar.get_health()
        print("Health:", status, "error code", code)
        if status == "Error":
            raise RuntimeError(f"Lidar reports health Error (code {code})")

        for i, scan in enumerate(lidar.iter_scans(max_buf_meas=3000)):
            if i < WARMUP_SCANS:
                print(f"  warm-up scan {i + 1}/{WARMUP_SCANS}: {len(scan)} points")
                continue
            return status, scan
    finally:
        try:
            lidar.stop()
            lidar.stop_motor()
        except Exception:
            pass
        lidar.disconnect()


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else find_port()
    print(f"Using port {port} @ {BAUD} baud")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            status, scan = grab_scan(port)
            break
        except RPLidarException as e:
            # "Incorrect descriptor" etc.: the lidar can boot mid-message; retry.
            print(f"Attempt {attempt}/{MAX_ATTEMPTS} failed: {e}")
            if attempt == MAX_ATTEMPTS:
                sys.exit("Giving up. If this keeps failing with no data, swap the TX/RX (green/white) wires.")
            time.sleep(1)

    xs, ys = [], []
    for _quality, angle_deg, dist_mm in scan:
        if dist_mm <= 0:
            continue
        a = math.radians(angle_deg)
        xs.append(dist_mm * math.cos(a) / 1000.0)
        ys.append(dist_mm * math.sin(a) / 1000.0)

    print(f"Points in scan: {len(scan)} ({len(xs)} with valid distance)")

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(xs, ys, s=3)
    ax.scatter([0], [0], c="red", marker="x", label="lidar")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"RPLIDAR A1 scan - {port} - {len(xs)} points - health {status}")
    ax.legend()
    fig.savefig(OUT_FILE, dpi=120, bbox_inches="tight")
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()
