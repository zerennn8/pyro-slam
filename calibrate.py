"""Fit the camera -> thermal mapping (scale + offset per axis) with a lighter.

    python calibrate.py                  # Pi, real AMG8833
    python calibrate.py --fake-thermal   # laptop dry run (see below)

For each of 4 target rings:
  1. Hold a lit lighter at the ring, ~0.5-1 m from the sensors, and press SPACE.
     The frame freezes. The flame (brightest spot) gets a green cross; the hot spot
     the heat sensor saw is shown on the right panel.
  2. If the green cross is not on the flame, click the flame. ENTER accepts, R retakes.
After 4 points the fit and the per-point error (in thermal cells) are printed and the
heatmap is redrawn with the new mapping, so you can check it lines up live. Then press
S to write it into config.yaml (calibration:), R to start over, or Q to quit without saving.

--fake-thermal: there is no real flame, so click the video to "hold the lighter"
there. The fake sensor places its hot spot using a hidden "true" mapping (the config
mapping, deliberately skewed), and the fit should recover it.
"""
import argparse
import logging
import re
import sys

import cv2
import numpy as np
import yaml

from fire_detect import open_camera
from overlay import ThermalOverlay, text
from thermal import CamThermalMap, ThermalReader, hot_spot

log = logging.getLogger("calibrate")
WIN = "calibrate"
TARGETS = [("top-left", 0.2, 0.2), ("top-right", 0.8, 0.2),
           ("bottom-right", 0.8, 0.8), ("bottom-left", 0.2, 0.8)]
KEYS = ("scale_x", "offset_x", "scale_y", "offset_y")


def flame_point(frame):
    """Brightest blob in the frame (with locked exposure that is the lighter flame)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (11, 11), 0)
    _, _, _, (x, y) = cv2.minMaxLoc(gray)
    return float(x), float(y)


def save_calibration(path, params):
    """Rewrite the four values inside `calibration:` in place, keeping comments/layout."""
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    in_block, done = False, set()
    pat = re.compile(r"^(\s+)(scale_x|offset_x|scale_y|offset_y):[ \t]*[^#\r\n]*?([ \t]*#[^\r\n]*)?(\r?\n)?$")
    for i, line in enumerate(lines):
        if re.match(r"^calibration:\s*(#.*)?$", line):
            in_block = True
            continue
        if in_block:
            if re.match(r"^[^\s#]", line):     # next top-level key ends the block
                break
            m = pat.match(line)
            if m:
                lines[i] = f"{m[1]}{m[2]}: {params[m[2]]:.6g}{m[3] or ''}{m[4] or ''}"
                done.add(m[2])
    if done != set(KEYS):
        raise ValueError(f"config {path} has no complete calibration: block "
                         f"(found {sorted(done)})")
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def thermal_panel(temps, height, mark=None):
    """Square upscaled thermal image with an optional (col, row) marker."""
    rows, cols = temps.shape
    med = float(np.median(temps))
    img = np.clip((temps - med) / 60.0, 0, 1)
    img = cv2.applyColorMap((img * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (height * cols // rows, height), interpolation=cv2.INTER_NEAREST)
    if mark is not None:
        cs = height / rows
        cv2.drawMarker(img, (int(mark[0] * cs), int(mark[1] * cs)), (0, 255, 0),
                       cv2.MARKER_CROSS, 24, 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fake-thermal", action="store_true")
    ap.add_argument("--camera", help="override camera index/path")
    ap.add_argument("--scale", type=int, default=2, help="display upscale")
    ap.add_argument("--min-dT", type=float, default=8.0,
                    help="reject a capture if the hot spot is less than this above the median")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cam = cfg["camera"]
    size = (cam["width"], cam["height"])
    s = args.scale

    reader = ThermalReader.from_config(cfg["thermal"], fake=args.fake_thermal).start()
    cap = open_camera(cam, args.camera)
    if cap is None:
        reader.stop()
        return 1
    rows, cols = reader.sensor.rows, reader.sensor.cols
    cmap = CamThermalMap.from_config(cfg["calibration"], rows, cols)
    ov = ThermalOverlay(cmap, size, s, cfg["fusion"].get("overlay_alpha", 0.4))

    fake = reader.sensor if args.fake_thermal else None
    if fake is not None:
        c = cfg["calibration"]
        truth = CamThermalMap(c["scale_x"] * 0.85, c["offset_x"] + 0.6,
                              c["scale_y"] * 1.1, c["offset_y"] - 0.4, rows, cols)
        log.info("fake truth: sx=%.4f ox=%.2f sy=%.4f oy=%.2f", truth.sx, truth.ox, truth.sy, truth.oy)
        fake.clear_spot()

    ui = {"click": None, "fake_click": None}

    def on_mouse(evt, u, v, *_):
        if evt == cv2.EVENT_LBUTTONDOWN and u < size[0] * s:
            ui["click"] = (u / s, v / s)

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)

    cam_pts, th_pts = [], []
    frozen = None          # (frame, temps, cam_pt, th_pt) while reviewing a capture
    fitted = None          # (params, residuals) once 4 points are in
    msg = ""
    try:
        while True:
            if frozen is None:
                ok, frame = cap.read()
                if not ok:
                    log.error("frame grab failed")
                    break
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size)
                th = reader.latest()
                temps = th.temps if th is not None else None
            else:
                frame, temps = frozen[0], frozen[1]

            # clicks: in fake live mode they move the fake lighter; when frozen they fix the flame
            if ui["click"] is not None:
                x, y = ui["click"]
                ui["click"] = None
                if frozen is not None:
                    frozen = (frozen[0], frozen[1], (x, y), frozen[3])
                elif fake is not None:
                    fake.set_spot(*truth.to_thermal(x, y), 50.0)
                    ui["fake_click"] = (x, y)

            view = cv2.resize(frame, ov.size)
            if temps is not None:
                med = float(np.median(temps))
                ov.draw_heatmap(view, temps, med, med + 60)
            ov.draw_grid(view)
            i = len(cam_pts)
            if fitted is None and i < len(TARGETS):
                name, fx, fy = TARGETS[i]
                cv2.circle(view, (int(fx * size[0] * s), int(fy * size[1] * s)), 18, (0, 255, 0), 2)
                prompt = (f"[{i + 1}/4] {name}: ENTER accept, click flame to fix, R retake"
                          if frozen else f"[{i + 1}/4] hold lighter at {name} ring, SPACE capture")
            else:
                prompt = "S save to config, R redo, Q quit"
            for (x, y) in cam_pts:
                cv2.drawMarker(view, (int(x * s), int(y * s)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
            mark = None
            if frozen is not None:
                x, y = frozen[2]
                cv2.drawMarker(view, (int(x * s), int(y * s)), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
                mark = frozen[3][:2]
            text(view, prompt, (6, 18))
            if msg:
                text(view, msg, (6, 40), (0, 220, 255))
            if temps is not None:
                panel = thermal_panel(temps, view.shape[0], mark)
            else:
                panel = np.zeros((view.shape[0], view.shape[0], 3), np.uint8)
                text(panel, "THERMAL STALE", (10, 30), (0, 0, 255))
            cv2.imshow(WIN, np.hstack([view, panel]))

            key = cv2.waitKey(1 if frozen is None else 30) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                if frozen is not None:
                    frozen = None
                else:
                    cam_pts, th_pts, fitted, msg = [], [], None, "restarted"
                    ov = ThermalOverlay(cmap, size, s, ov.alpha)
            elif key == ord(" ") and frozen is None and fitted is None:
                if temps is None:
                    msg = "no fresh thermal frame - is the sensor connected?"
                    continue
                col, row, dT = hot_spot(temps)
                if dT < args.min_dT:
                    msg = f"hot spot only {dT:.1f}C above median (< {args.min_dT}); move closer"
                    continue
                cpt = ui["fake_click"] if fake is not None and ui["fake_click"] else flame_point(frame)
                frozen = (frame.copy(), temps.copy(), cpt, (col, row, dT))
                msg = f"thermal hot spot col={col:.2f} row={row:.2f} dT={dT:.0f}C"
            elif key in (13, 10) and frozen is not None:
                cam_pts.append(frozen[2])
                th_pts.append(frozen[3][:2])
                log.info("point %d: camera (%.1f, %.1f) -> thermal (%.2f, %.2f) dT=%.1f",
                         len(cam_pts), *frozen[2], *frozen[3])
                frozen, msg = None, ""
                if fake is not None:
                    fake.clear_spot()
                    ui["fake_click"] = None
                if len(cam_pts) == len(TARGETS):
                    try:
                        params, resid = CamThermalMap.fit(cam_pts, th_pts)
                    except ValueError as e:
                        msg = f"fit failed: {e}; R to redo"
                        continue
                    fitted = (params, resid)
                    rms = float(np.sqrt(np.mean(resid ** 2)))
                    log.info("fit: %s", "  ".join(f"{k}={params[k]:.5f}" for k in KEYS))
                    log.info("residuals (cells): %s  rms=%.2f",
                             " ".join(f"{r:.2f}" for r in resid), rms)
                    if rms > 0.5:
                        log.warning("rms error > 0.5 cell: check the points or redo")
                    msg = f"fit rms {rms:.2f} cells - heatmap now uses the new mapping"
                    ov = ThermalOverlay(CamThermalMap(*(params[k] for k in KEYS), rows, cols),
                                        size, s, ov.alpha)
            elif key == ord("s") and fitted is not None:
                save_calibration(args.config, fitted[0])
                log.info("saved calibration to %s", args.config)
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
