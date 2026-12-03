"""Stage 1 fire detector: HSV color mask, per-blob flicker/core/persistence confidence.

Usage:  python fire_detect.py --show --no-gpio
"""
import argparse
import logging
import sys
import time

import cv2
import yaml

from blobs import BlobAnalyzer
from detectors import YoloDetector

log = logging.getLogger("fire")


class Alerts:
    """LED + buzzer on while alarm is on. No-op with --no-gpio."""

    def __init__(self, cfg, enabled):
        self.led = self.buzzer = None
        if enabled:
            from gpiozero import LED, Buzzer  # imported lazily: laptop has no GPIO
            self.led = LED(cfg["led_pin"])
            self.buzzer = Buzzer(cfg["buzzer_pin"])

    def set(self, on):
        self.set_outputs(led=on, buzzer=on)

    def set_outputs(self, led, buzzer):
        for dev, on in ((self.led, led), (self.buzzer, buzzer)):
            if dev is not None:
                dev.on() if on else dev.off()

    def close(self):
        self.set(False)
        for dev in (self.led, self.buzzer):
            if dev is not None:
                dev.close()



def set_exposure(cap, cam):
    """Disable auto-exposure, set manual exposure, and report what the driver kept."""
    want_ae, want_exp = cam["auto_exposure"], cam["exposure"]
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, want_ae)
    cap.set(cv2.CAP_PROP_EXPOSURE, want_exp)
    got_ae = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
    got_exp = cap.get(cv2.CAP_PROP_EXPOSURE)
    log.info("auto_exposure: requested %s, camera reports %s", want_ae, got_ae)
    log.info("exposure:      requested %s, camera reports %s", want_exp, got_exp)
    if abs(got_ae - want_ae) > 1e-3 or abs(got_exp - want_exp) > 1e-3:
        log.warning("camera did not accept the exposure settings as requested; the driver may "
                    "ignore them. Try --camera-settings to set exposure in the driver dialog.")


def open_camera(cam, override=None):
    """Open the camera from the `camera:` config section; returns cap or None."""
    dev = override if override is not None else cam["device"]
    if isinstance(dev, str) and dev.isdigit():
        dev = int(dev)
    # DirectShow is the reliable backend for USB webcams on Windows; V4L2 on Linux.
    backend = {"win32": cv2.CAP_DSHOW, "linux": cv2.CAP_V4L2}.get(sys.platform, cv2.CAP_ANY)
    cap = cv2.VideoCapture(dev, backend)
    if not cap.isOpened():
        log.error("cannot open camera %s", dev)
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    if cam.get("manual_exposure"):
        set_exposure(cap, cam)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--show", action="store_true", help="display frame + mask windows")
    ap.add_argument("--no-gpio", action="store_true", help="skip LED/buzzer (laptop testing)")
    ap.add_argument("--camera", help="override camera index/path")
    ap.add_argument("--detector", choices=["yolo", "color"], default="yolo",
                    help="yolo: pretrained fire/smoke model; color: HSV blob scoring")
    ap.add_argument("--debug", action="store_true",
                    help="print per-blob scores each frame and show the core mask window")
    ap.add_argument("--camera-settings", action="store_true",
                    help="open the driver's settings dialog (DirectShow) to see available controls")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cam = cfg["camera"]
    cap = open_camera(cam, args.camera)
    if cap is None:
        return 1
    size = (cam["width"], cam["height"])

    if args.camera_settings:
        # Opens a dialog; blocks until closed on most drivers. Changes made there
        # override the config values above for this session.
        cap.set(cv2.CAP_PROP_SETTINGS, 1)

    alerts = Alerts(cfg["gpio"], enabled=not args.no_gpio)
    use_yolo = args.detector == "yolo"
    if use_yolo:
        detector = YoloDetector(cfg["yolo"])
        persist_k = cfg["yolo"]["persist_frames"]
    else:
        analyzer = BlobAnalyzer(cfg)
        thresh = cfg["blob"]["alarm_threshold"]
    log.info("detector: %s", args.detector)
    last = time.perf_counter()
    fps = 0.0

    def draw(view, box, text, color):
        x, y, w, h = box
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        cv2.putText(view, text, (x, max(y - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    RED, YELLOW, GRAY = (0, 0, 255), (0, 255, 255), (200, 200, 200)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.error("frame grab failed")
                break
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size)

            view = frame.copy() if args.show else None
            if use_yolo:
                dets = detector.detect(frame)
                alarm = detector.alarm()
                summary = "fire=%d smoke=%d" % (sum(d.label == "fire" for d in dets),
                                                sum(d.label == "smoke" for d in dets))
                detail = ["  %s %.2f box=%s%s" % (d.label, d.conf, d.box,
                          " streak %d/%d" % (detector.streak_of(d), persist_k)
                          if d.label == "fire" else "") for d in dets]
                if args.show:
                    for d in dets:
                        if d.label == "fire":
                            persisted = detector.streak_of(d) >= persist_k
                            draw(view, d.box, f"fire {d.conf:.2f}", RED if persisted else YELLOW)
                        else:
                            draw(view, d.box, f"smoke {d.conf:.2f}", GRAY)
            else:
                mask, blobs = analyzer.process(frame)
                alarm = any(b.confidence >= thresh for b in blobs)
                summary = "blobs=%d" % len(blobs)
                detail = ["  blob%d box=%s area=%d s_flicker=%.2f s_core=%.2f s_persist=%.2f "
                          "(streak %d) conf=%.2f" % (i, b.box, b.area, b.s_flicker, b.s_core,
                          b.s_persist, b.streak, b.confidence) for i, b in enumerate(blobs)]
                if args.show:
                    for b in blobs:
                        draw(view, b.box, f"fire {b.confidence:.2f}",
                             RED if b.confidence >= thresh else YELLOW)
            alerts.set(alarm)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6) if fps else 1 / max(now - last, 1e-6)
            last = now
            log.info("%s fps=%.1f%s", summary, fps, "  ALARM" if alarm else "")
            if args.debug:
                for line in detail:
                    log.info(line)

            if args.show:
                cv2.imshow("frame", view)
                if not use_yolo:
                    cv2.imshow("mask", mask)
                    if args.debug:
                        cv2.imshow("core", analyzer.core)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        alerts.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
