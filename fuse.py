"""Double-verification fire detector: YOLO camera boxes x AMG8833 heat grid.

    CONFIRMED -> buzzer + LED      SUSPECT -> LED only      CLEAR -> both off
State changes are logged with timestamps to the console and to fusion.log_file.

Pi:      python fuse.py
Laptop:  python fuse.py --show --no-gpio --fake-thermal
         (--show + --fake-thermal: click the video to put the fake hot spot there,
          +/- change its dT, a = auto orbit, x = no hot spot, q = quit)
"""
import argparse
import logging
import os
import sys
import time

import cv2
import yaml

from detectors import YoloDetector
from fire_detect import Alerts, open_camera
from fusion import FusionEngine, State
from overlay import ThermalOverlay, draw_fusion
from thermal import CamThermalMap, ThermalReader

log = logging.getLogger("fuse")
WIN = "fusion"


def event_logger(path):
    """'fusion.events' logger: console (via root) + file, full date + ms timestamps."""
    ev = logging.getLogger("fusion.events")
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s",
                                          datefmt="%Y-%m-%d %H:%M:%S"))
        ev.addHandler(fh)
    return ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--show", action="store_true", help="camera + thermal heatmap window")
    ap.add_argument("--show-scale", type=int, default=2, help="display upscale (default 2)")
    ap.add_argument("--no-gpio", action="store_true", help="skip LED/buzzer (laptop testing)")
    ap.add_argument("--fake-thermal", action="store_true", help="synthetic heat sensor, no I2C")
    ap.add_argument("--camera", help="override camera index/path")
    ap.add_argument("--debug", action="store_true", help="per-frame log + per-cell dT on screen")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    fcfg, cam = cfg["fusion"], cfg["camera"]
    events = event_logger(fcfg.get("log_file"))

    try:
        reader = ThermalReader.from_config(cfg["thermal"], fake=args.fake_thermal).start()
    except OSError as e:
        log.error("%s", e)
        return 1
    cap = open_camera(cam, args.camera)
    if cap is None:
        reader.stop()
        return 1
    size = (cam["width"], cam["height"])
    detector = YoloDetector(cfg["yolo"])
    cmap = CamThermalMap.from_config(cfg["calibration"], reader.sensor.rows, reader.sensor.cols)
    engine = FusionEngine(fcfg, cmap)
    alerts = Alerts(cfg["gpio"], enabled=not args.no_gpio)
    ov = ThermalOverlay(cmap, size, args.show_scale, fcfg.get("overlay_alpha", 0.4)) \
        if args.show else None

    fake = reader.sensor if args.fake_thermal else None
    fake_dT = [45.0]
    if args.show:
        cv2.namedWindow(WIN)
        if fake is not None:
            def on_mouse(evt, u, v, *_):
                if evt == cv2.EVENT_LBUTTONDOWN:
                    col, row = cmap.to_thermal(u / args.show_scale, v / args.show_scale)
                    fake.set_spot(col, row, fake_dT[0])
            cv2.setMouseCallback(WIN, on_mouse)

    events.info("start: state CLEAR, thermal=%s, calibration sx=%.4f ox=%.2f sy=%.4f oy=%.2f",
                "FAKE" if fake else "AMG8833", cmap.sx, cmap.ox, cmap.sy, cmap.oy)
    was_fresh = None
    last, fps = time.perf_counter(), 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.error("frame grab failed")
                break
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size)

            fires = [d for d in detector.detect(frame) if d.label == "fire"]
            thermal = reader.latest()
            res = engine.update(fires, thermal)
            alerts.set_outputs(led=res.state >= State.SUSPECT, buzzer=res.state == State.CONFIRMED)

            fresh = thermal is not None
            if fresh != was_fresh and was_fresh is not None:
                events.warning("thermal %s (age %s)", "back" if fresh else "STALE",
                               "%.2fs" % reader.age() if reader.age() is not None else "n/a")
            was_fresh = fresh
            if res.changed:
                boxes = "; ".join(f"box={b.box} c_v={b.c_v:.2f} dT={b.dT:.1f} s_T={b.s_T:.2f} "
                                  f"c={b.c:.2f} streak={b.streak}" for b in res.boxes)
                events.info("%s -> %s: %s | max_dT=%.1f%s", res.prev_state.name,
                            res.state.name, res.reason, res.max_dT,
                            f" | {boxes}" if boxes else "")

            now = time.perf_counter()
            dt = max(now - last, 1e-6)
            fps = 0.9 * fps + 0.1 / dt if fps else 1 / dt
            last = now
            if args.debug:
                log.info("%s fps=%.1f %s", res.state.name, fps, res.reason)

            if args.show:
                view = cv2.resize(frame, ov.size, interpolation=cv2.INTER_LINEAR)
                extra = [f"{fps:.0f} fps"]
                if fake is not None:
                    extra.append(f"FAKE thermal [{fake.mode}] click=place  +/-: dT {fake_dT[0]:.0f}"
                                 "  a=auto x=off")
                draw_fusion(ov, view, res, thermal, fcfg, extra, debug=args.debug)
                cv2.imshow(WIN, view)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if fake is not None:
                    if key in (ord("+"), ord("=")):
                        fake_dT[0] += 5
                    elif key == ord("-"):
                        fake_dT[0] = max(0.0, fake_dT[0] - 5)
                    elif key == ord("a"):
                        fake.auto()
                    elif key == ord("x"):
                        fake.clear_spot()
                    if key in (ord("+"), ord("="), ord("-")) and fake.mode == "manual":
                        col, row, _ = fake.spot
                        fake.set_spot(col, row, fake_dT[0])
    except KeyboardInterrupt:
        pass
    finally:
        events.info("stop: state %s", engine.state.name)
        alerts.close()
        reader.stop()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
