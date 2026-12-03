"""Heat sensor input: AMG8833 (Panasonic Grid-EYE, 8x8 thermopile array) over I2C.

The sensor updates at ~10 Hz while the camera runs at ~30 fps, so a background
thread polls it and keeps only the latest frame + timestamp. Frames older than
`stale_s` are treated as missing (latest() returns None).

Also here: FakeAMG8833 (synthetic hot spot for laptop testing) and CamThermalMap
(camera pixel -> thermal cell, scale + offset per axis, fitted by calibrate.py).

Quick check on the Pi:   python thermal.py            (prints the grid at 2 Hz)
On the laptop:           python thermal.py --fake-thermal --show
"""
import argparse
import logging
import math
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("thermal")


# --------------------------------------------------------------------------- sensors

def decode_pixels(raw, rows=8, cols=8):
    """AMG8833 pixel registers -> deg C. Each pixel is a little-endian 12-bit
    two's-complement value, 0.25 C per LSB."""
    v = np.frombuffer(bytes(raw), dtype="<u2").astype(np.int32) & 0x0FFF
    v = np.where(v & 0x800, v - 0x1000, v)
    return (v * 0.25).astype(np.float32).reshape(rows, cols)


class AMG8833:
    """Minimal smbus2 driver. Register map from the Panasonic AMG88xx datasheet."""
    REG_PCTL, REG_RST, REG_FPSC, REG_INTC, REG_PIXEL = 0x00, 0x01, 0x02, 0x03, 0x80
    rows = cols = 8

    def __init__(self, bus=1, address=0x69):
        from smbus2 import SMBus  # imported lazily: laptop has no I2C
        self.addr = address
        self.bus = SMBus(bus)
        try:
            self.bus.write_byte_data(address, self.REG_PCTL, 0x00)  # normal mode
            self.bus.write_byte_data(address, self.REG_RST, 0x3F)   # initial reset
            self.bus.write_byte_data(address, self.REG_INTC, 0x00)  # interrupts off
            self.bus.write_byte_data(address, self.REG_FPSC, 0x00)  # 10 fps
        except OSError as e:
            self.bus.close()
            raise OSError(f"no AMG8833 answering at I2C bus {bus} address 0x{address:02x} "
                          f"(check `sudo i2cdetect -y {bus}`): {e}") from e
        time.sleep(0.1)  # datasheet: first frame valid after reset settles

    def read(self):
        raw = []
        for off in range(0, 128, 32):  # SMBus block reads are capped at 32 bytes
            raw += self.bus.read_i2c_block_data(self.addr, self.REG_PIXEL + off, 32)
        return decode_pixels(raw)

    def close(self):
        self.bus.close()


class FakeAMG8833:
    """Synthetic 8x8 frame: ambient + noise + one Gaussian hot spot.

    By default the spot orbits the grid while its peak dT ramps 0 -> peak_dT -> 0
    over `period_s`, so every fusion state shows up within one cycle. Call
    set_spot() to pin it (e.g. from a mouse click), clear_spot() to remove it, or
    auto() to go back to orbiting.
    """
    rows = cols = 8

    def __init__(self, ambient=22.0, noise=0.3, spot_sigma=0.8, period_s=24.0, peak_dT=75.0,
                 seed=None):
        self.ambient, self.noise, self.sigma = ambient, noise, spot_sigma
        self.period, self.peak = period_s, peak_dT
        self.rng = np.random.default_rng(seed)
        self.t0 = time.monotonic()
        self.mode = "auto"
        self.spot = (3.5, 3.5, 0.0)   # col, row (continuous cell coords), dT
        yy, xx = np.mgrid[0:self.rows, 0:self.cols]
        self._cc, self._rr = xx + 0.5, yy + 0.5   # cell centers

    def set_spot(self, col, row, dT):
        self.mode, self.spot = "manual", (col, row, dT)

    def clear_spot(self):
        self.mode = "off"

    def auto(self):
        self.mode, self.t0 = "auto", time.monotonic()

    def _current_spot(self):
        if self.mode == "off":
            return None
        if self.mode == "manual":
            return self.spot
        ph = ((time.monotonic() - self.t0) % self.period) / self.period
        dT = self.peak * (1 - abs(2 * ph - 1))            # triangle 0 -> peak -> 0
        ang = 2 * math.pi * ph
        return 4 + 2.2 * math.cos(ang), 4 + 2.2 * math.sin(ang), dT

    def read(self):
        t = self.ambient + self.rng.normal(0, self.noise, (self.rows, self.cols))
        s = self._current_spot()
        if s is not None:
            col, row, dT = s
            t += dT * np.exp(-((self._cc - col) ** 2 + (self._rr - row) ** 2) / (2 * self.sigma ** 2))
        return t.astype(np.float32)

    def close(self):
        pass


def make_sensor(tcfg, fake):
    if fake:
        f = tcfg.get("fake", {})
        return FakeAMG8833(f.get("ambient", 22.0), f.get("noise", 0.3), f.get("spot_sigma", 0.8),
                           f.get("period_s", 24.0), f.get("peak_dT", 75.0))
    if tcfg.get("sensor", "amg8833") != "amg8833":
        raise ValueError(f"unsupported thermal sensor {tcfg['sensor']!r}")
    return AMG8833(tcfg.get("i2c_bus", 1), tcfg.get("address", 0x69))


# --------------------------------------------------------------------------- reader thread

@dataclass
class ThermalFrame:
    temps: np.ndarray   # (rows, cols) deg C, oriented to match the camera
    t: float            # time.monotonic() when it was read
    seq: int            # increments per new frame (lets callers count thermal frames)


def orient(temps, rotate=0, flip_h=False, flip_v=False):
    """Rotate clockwise by `rotate` degrees, then mirror. Fixes how the sensor is mounted."""
    if rotate % 360:
        temps = np.rot90(temps, k=-(rotate // 90) % 4)
    if flip_h:
        temps = temps[:, ::-1]
    if flip_v:
        temps = temps[::-1, :]
    return np.ascontiguousarray(temps)


class ThermalReader:
    """Polls `sensor` at `hz` in a daemon thread; latest() returns the newest frame
    or None if it is older than stale_s (sensor unplugged, I2C errors, not started)."""

    def __init__(self, sensor, hz=10.0, stale_s=0.5, rotate=0, flip_h=False, flip_v=False):
        self.sensor, self.period, self.stale_s = sensor, 1.0 / hz, stale_s
        self.orient = dict(rotate=rotate, flip_h=flip_h, flip_v=flip_v)
        self._lock = threading.Lock()
        self._frame = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="thermal", daemon=True)
        self.errors = 0

    @classmethod
    def from_config(cls, tcfg, fake=False):
        # The fake sensor is generated in camera orientation already, so skip the
        # mounting fix-ups (otherwise a clicked hot spot would land mirrored).
        o = (0, False, False) if fake else \
            (tcfg.get("rotate", 0), tcfg.get("flip_h", False), tcfg.get("flip_v", False))
        return cls(make_sensor(tcfg, fake), tcfg.get("hz", 10), tcfg.get("stale_s", 0.5), *o)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        seq, failing = 0, False
        nxt = time.monotonic()
        while not self._stop.is_set():
            try:
                temps = orient(self.sensor.read(), **self.orient)
                seq += 1
                with self._lock:
                    self._frame = ThermalFrame(temps, time.monotonic(), seq)
                if failing:
                    log.info("thermal sensor reading again")
                failing = False
            except OSError as e:   # I2C glitch / unplugged: keep trying, frame goes stale
                self.errors += 1
                if not failing:
                    log.warning("thermal read failed: %s", e)
                failing = True
            nxt += self.period
            delay = nxt - time.monotonic()
            if delay < 0:          # fell behind; don't try to catch up in a burst
                nxt, delay = time.monotonic(), 0
            self._stop.wait(delay)

    def latest(self, now=None):
        """Newest frame if fresher than stale_s, else None."""
        with self._lock:
            f = self._frame
        if f is None:
            return None
        now = time.monotonic() if now is None else now
        return f if now - f.t <= self.stale_s else None

    def age(self):
        with self._lock:
            f = self._frame
        return None if f is None else time.monotonic() - f.t

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.sensor.close()


# --------------------------------------------------------------------------- calibration map

class CamThermalMap:
    """col = scale_x * x + offset_x,  row = scale_y * y + offset_y.

    (x, y) are camera pixels in the processing frame (camera.width x height);
    (col, row) are continuous thermal coords: cell (r, c) spans [c, c+1) x [r, r+1).
    """

    def __init__(self, scale_x, offset_x, scale_y, offset_y, rows=8, cols=8):
        self.sx, self.ox, self.sy, self.oy = scale_x, offset_x, scale_y, offset_y
        self.rows, self.cols = rows, cols

    @classmethod
    def from_config(cls, c, rows=8, cols=8):
        return cls(c["scale_x"], c["offset_x"], c["scale_y"], c["offset_y"], rows, cols)

    def to_thermal(self, x, y):
        return self.sx * x + self.ox, self.sy * y + self.oy

    def to_camera(self, col, row):
        return (col - self.ox) / self.sx, (row - self.oy) / self.sy

    def box_cells(self, box):
        """Thermal cell slice (r0, r1, c0, c1) covered by camera box (x, y, w, h),
        or None if the box falls entirely outside the thermal grid. Any partially
        covered cell counts, so a box never maps to zero cells while on-grid."""
        x, y, w, h = box
        ca, ra = self.to_thermal(x, y)
        cb, rb = self.to_thermal(x + w, y + h)
        c0, c1 = math.floor(min(ca, cb)), math.ceil(max(ca, cb))
        r0, r1 = math.floor(min(ra, rb)), math.ceil(max(ra, rb))
        c1 = max(c1, c0 + 1)
        r1 = max(r1, r0 + 1)
        c0, c1 = max(c0, 0), min(c1, self.cols)
        r0, r1 = max(r0, 0), min(r1, self.rows)
        if c0 >= c1 or r0 >= r1:
            return None
        return r0, r1, c0, c1

    @staticmethod
    def fit(cam_pts, th_pts):
        """Least-squares scale+offset per axis from matched (x, y) <-> (col, row).
        Returns (params dict, per-point residuals in cells)."""
        cam, th = np.asarray(cam_pts, float), np.asarray(th_pts, float)
        if len(cam) < 2:
            raise ValueError("need at least 2 points")
        params, res = {}, np.zeros(len(cam))
        for i, axis in enumerate("xy"):
            if np.ptp(cam[:, i]) < 1e-6:
                raise ValueError(f"all points share the same camera {axis}; spread them out")
            A = np.column_stack([cam[:, i], np.ones(len(cam))])
            (s, o), *_ = np.linalg.lstsq(A, th[:, i], rcond=None)
            params[f"scale_{axis}"], params[f"offset_{axis}"] = float(s), float(o)
            res = res + (A @ [s, o] - th[:, i]) ** 2
        return params, np.sqrt(res)


def hot_spot(temps):
    """Sub-cell location (col, row) of the hottest spot: weighted centroid of
    temp-above-median in the 3x3 window around the max. Also returns its dT."""
    med = float(np.median(temps))
    r, c = np.unravel_index(int(np.argmax(temps)), temps.shape)
    r0, r1 = max(r - 1, 0), min(r + 2, temps.shape[0])
    c0, c1 = max(c - 1, 0), min(c + 2, temps.shape[1])
    w = np.clip(temps[r0:r1, c0:c1] - med, 0, None)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    tot = w.sum()
    if tot <= 0:
        return c + 0.5, r + 0.5, 0.0
    return float((w * (xx + 0.5)).sum() / tot), float((w * (yy + 0.5)).sum() / tot), \
        float(temps[r, c] - med)


# --------------------------------------------------------------------------- CLI test

def main():
    import yaml
    ap = argparse.ArgumentParser(description="Read the heat sensor and print/show frames.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fake-thermal", action="store_true", help="synthetic hot spot, no I2C")
    ap.add_argument("--show", action="store_true", help="show an upscaled heatmap window")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    with open(args.config) as f:
        tcfg = yaml.safe_load(f)["thermal"]

    reader = ThermalReader.from_config(tcfg, fake=args.fake_thermal).start()
    last_seq, n, t0 = 0, 0, time.monotonic()
    try:
        while True:
            fr = reader.latest()
            if args.show:
                import cv2
                if fr is not None:
                    med = np.median(fr.temps)
                    img = np.clip((fr.temps - med) / 60.0, 0, 1)
                    img = cv2.applyColorMap((img * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    cv2.imshow("thermal", cv2.resize(img, (320, 320), interpolation=cv2.INTER_NEAREST))
                if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                    break
            else:
                time.sleep(0.5)
                if fr is None:
                    log.warning("no fresh frame (age=%s)", reader.age())
                    continue
                n += fr.seq - last_seq
                last_seq = fr.seq
                med = float(np.median(fr.temps))
                print(f"\nmedian {med:.1f} C  max {fr.temps.max():.1f} C  "
                      f"rate {n / (time.monotonic() - t0):.1f} Hz")
                for row in fr.temps:
                    print(" ".join(f"{v:5.1f}" for v in row))
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()


if __name__ == "__main__":
    main()
