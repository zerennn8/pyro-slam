"""Live 2D lidar SLAM on Windows: RPLIDAR A1 (via Leonardo bridge) + BreezySLAM.

Usage:
    python slam_map.py                 # run until Esc / window close / Ctrl+C
    python slam_map.py --seconds 10    # stop by itself after 10 s
    python slam_map.py --port COM5 --out map.png

No odometry: pose comes purely from scan matching (RMHC_SLAM), so move the
lidar slowly and keep it level. On exit, map.png is saved and the lidar is
always stopped and disconnected.

NOTE: not yet run. Needs BreezySLAM, which needs a C compiler (MSVC Build Tools) to install.
"""
import argparse
import math
import threading
import time

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np
from breezyslam.algorithms import RMHC_SLAM
from breezyslam.sensors import RPLidarA1 as LaserModel
from rplidar import RPLidar, RPLidarException

BAUD = 115200
MAP_SIZE_PIXELS = 800
MAP_SIZE_METERS = 10
MIN_RANGE_MM = 250          # drop points closer than 0.25 m (chassis / laptop)
MIN_SAMPLES = 100           # scans with fewer valid points reuse the previous scan
CONNECT_ATTEMPTS = 3        # lidar sometimes boots mid-message -> "Incorrect descriptor"


class SlamWorker(threading.Thread):
    """Owns the lidar: reads scans, feeds SLAM, always stops/disconnects on exit."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.slam = RMHC_SLAM(LaserModel(), MAP_SIZE_PIXELS, MAP_SIZE_METERS)
        self.mapbytes = bytearray(MAP_SIZE_PIXELS * MAP_SIZE_PIXELS)
        self.pose = (MAP_SIZE_METERS * 500.0, MAP_SIZE_METERS * 500.0, 0.0)  # mm, mm, deg
        self.trajectory = []
        self.scans = 0
        self.last_points = 0
        self.error = None

    def _connect(self):
        for attempt in range(1, CONNECT_ATTEMPTS + 1):
            lidar = RPLidar(self.port, baudrate=BAUD, timeout=3)
            try:
                lidar.clean_input()
                info = lidar.get_info()
                status, code = lidar.get_health()
                print(f"Lidar {info}  health={status} code={code}")
                if status == "Error":
                    raise RuntimeError(f"Lidar health Error (code {code})")
                return lidar
            except RPLidarException as e:
                print(f"Connect attempt {attempt}/{CONNECT_ATTEMPTS} failed: {e}")
                lidar.disconnect()
                if attempt == CONNECT_ATTEMPTS:
                    raise
                time.sleep(1)

    def run(self):
        lidar = None
        try:
            lidar = self._connect()
            prev = None
            for scan in lidar.iter_scans(max_buf_meas=3000):
                if self.stop_event.is_set():
                    break
                pts = [(a, d) for _q, a, d in scan if d >= MIN_RANGE_MM]
                if len(pts) >= MIN_SAMPLES:
                    prev = ([d for _a, d in pts], [a for a, _d in pts])
                if prev is None:
                    continue  # nothing good enough to match yet
                distances, angles = prev
                with self.lock:
                    self.slam.update(distances, scan_angles_degrees=angles)
                    self.pose = self.slam.getpos()
                    self.slam.getmap(self.mapbytes)
                    self.trajectory.append(self.pose[:2])
                    self.scans += 1
                    self.last_points = len(pts)
        except Exception as e:  # surface to the main thread
            self.error = e
        finally:
            if lidar is not None:
                try:
                    lidar.stop()
                    lidar.stop_motor()
                except Exception:
                    pass
                lidar.disconnect()
                print("Lidar stopped and disconnected.")

    def snapshot(self):
        with self.lock:
            return bytes(self.mapbytes), self.pose, list(self.trajectory), self.scans, self.last_points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM5")
    ap.add_argument("--seconds", type=float, default=0, help="auto-stop after N seconds (0 = run until Esc)")
    ap.add_argument("--out", default="map.png")
    args = ap.parse_args()

    worker = SlamWorker(args.port)
    worker.start()

    m_per_px = MAP_SIZE_METERS / MAP_SIZE_PIXELS
    fig, ax = plt.subplots(figsize=(8, 8))
    img = ax.imshow(np.full((MAP_SIZE_PIXELS, MAP_SIZE_PIXELS), 127, np.uint8), cmap="gray",
                    vmin=0, vmax=255, origin="lower", extent=[0, MAP_SIZE_METERS, 0, MAP_SIZE_METERS])
    (path_line,) = ax.plot([], [], "-", color="tab:blue", lw=1, alpha=0.7)
    arrow = None
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = ax.set_title("Starting lidar...")

    quit_flag = {"stop": False}
    fig.canvas.mpl_connect("key_press_event", lambda e: quit_flag.update(stop=e.key == "escape" or quit_flag["stop"]))
    fig.canvas.mpl_connect("close_event", lambda e: quit_flag.update(stop=True))

    start = time.time()
    try:
        plt.show(block=False)
        while not quit_flag["stop"] and worker.is_alive():
            if args.seconds and time.time() - start >= args.seconds:
                break
            mapbytes, (x_mm, y_mm, theta), traj, scans, npts = worker.snapshot()
            img.set_data(np.frombuffer(mapbytes, np.uint8).reshape(MAP_SIZE_PIXELS, MAP_SIZE_PIXELS))
            x, y = x_mm / 1000.0, y_mm / 1000.0
            if traj:
                t = np.asarray(traj) / 1000.0
                path_line.set_data(t[:, 0], t[:, 1])
            if arrow is not None:
                arrow.remove()
            th = math.radians(theta)
            arrow = ax.arrow(x, y, 0.4 * math.cos(th), 0.4 * math.sin(th), width=0.06,
                             head_width=0.2, head_length=0.2, color="red", length_includes_head=True)
            title.set_text(f"scans {scans}  pts {npts}  pose ({x:.2f}, {y:.2f}) m  {theta:.0f} deg   [Esc to quit]")
            plt.pause(0.2)
    except KeyboardInterrupt:
        print("Ctrl+C")
    finally:
        worker.stop_event.set()
        worker.join(timeout=5)
        mapbytes, (x_mm, y_mm, theta), traj, scans, npts = worker.snapshot()
        img.set_data(np.frombuffer(mapbytes, np.uint8).reshape(MAP_SIZE_PIXELS, MAP_SIZE_PIXELS))
        fig.savefig(args.out, dpi=100, bbox_inches="tight")
        print(f"Saved {args.out}: {scans} scans, last scan {npts} pts, "
              f"pose ({x_mm/1000:.2f}, {y_mm/1000:.2f}) m {theta:.1f} deg, {m_per_px*100:.2f} cm/px")
        if worker.error:
            print(f"Lidar error: {worker.error!r}")
        plt.close(fig)


if __name__ == "__main__":
    main()
