"""Double verification: fuse YOLO fire boxes (camera) with the AMG8833 heat grid.

Per fire box:
    dT  = max temp in the box's thermal cells - median temp of the whole frame
    s_T = clip((dT - dT_min) / (dT_max - dT_min), 0, 1)
    c   = sqrt(c_v * s_T)          (geometric mean: both sensors must agree)

States (priority order):
    CONFIRMED  thermal override: any cell dT > override_dT, camera box or not
    CONFIRMED  c >= confirm_c for confirm_frames consecutive camera frames in the same region
    SUSPECT    a sensor is high (c_v >= suspect_cv, or frame s_T >= suspect_sT) but not confirmed
    CLEAR      otherwise
"""
import math
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from blobs import BlobTracker


class State(IntEnum):
    CLEAR = 0
    SUSPECT = 1
    CONFIRMED = 2


@dataclass
class FusedBox:
    box: tuple             # x, y, w, h camera pixels
    c_v: float             # YOLO confidence
    dT: float              # nan if no thermal coverage / stale
    s_T: float
    c: float
    cells: tuple = None    # (r0, r1, c0, c1) or None
    streak: int = 0        # consecutive frames with c >= confirm_c in this region


@dataclass
class FusionResult:
    state: State
    reason: str
    boxes: list = field(default_factory=list)
    max_dT: float = float("nan")      # hottest cell vs frame median (nan if stale)
    hot_cell: tuple = None            # (row, col) of hottest cell
    thermal_ok: bool = False
    changed: bool = False             # state differs from the previous update()
    prev_state: State = State.CLEAR


class FusionEngine:
    def __init__(self, fcfg, cmap):
        self.cmap = cmap
        self.dT_min, self.dT_max = fcfg["dT_min"], fcfg["dT_max"]
        self.confirm_c, self.K = fcfg["confirm_c"], fcfg["confirm_frames"]
        self.override_dT = fcfg["override_dT"]
        self.override_frames = fcfg.get("override_frames", 1)
        self.suspect_cv, self.suspect_sT = fcfg["suspect_cv"], fcfg["suspect_sT"]
        # Region matching across frames, same rule as the YOLO-only persistence.
        self.tracker = BlobTracker(iou_min=fcfg.get("iou_match", 0.1),
                                   center_px=fcfg["center_match_px"])
        self.state = State.CLEAR
        self._override_count = 0
        self._last_seq = None

    def s_T(self, dT):
        if not math.isfinite(dT):
            return 0.0
        return float(np.clip((dT - self.dT_min) / (self.dT_max - self.dT_min), 0.0, 1.0))

    def update(self, fire_dets, thermal):
        """fire_dets: iterable of objects with .box (x,y,w,h) and .conf (camera fire boxes only).
        thermal: ThermalFrame or None (stale/missing)."""
        temps = None if thermal is None else thermal.temps
        res = FusionResult(State.CLEAR, "", thermal_ok=temps is not None)
        med = 0.0
        if temps is not None:
            med = float(np.median(temps))
            r, c = np.unravel_index(int(np.argmax(temps)), temps.shape)
            res.max_dT, res.hot_cell = float(temps[r, c] - med), (int(r), int(c))

        for d in fire_dets:
            cells = self.cmap.box_cells(d.box) if temps is not None else None
            dT = float(temps[cells[0]:cells[1], cells[2]:cells[3]].max() - med) \
                if cells is not None else float("nan")
            s_T = self.s_T(dT)
            res.boxes.append(FusedBox(tuple(d.box), float(d.conf), dT, s_T,
                                      math.sqrt(float(d.conf) * s_T), cells))

        strong = [b for b in res.boxes if b.c >= self.confirm_c]
        for b, s in zip(strong, self.tracker.update([b.box for b in strong])):
            b.streak = s

        # Override counts distinct thermal frames (10 Hz), not camera frames (30 fps).
        if thermal is None:
            self._override_count = 0
        elif thermal.seq != self._last_seq:
            self._last_seq = thermal.seq
            self._override_count = self._override_count + 1 if res.max_dT > self.override_dT else 0

        best = max(res.boxes, key=lambda b: (b.streak, b.c), default=None)
        stale = "" if temps is not None else " [thermal stale]"
        if self._override_count >= self.override_frames:
            res.state = State.CONFIRMED
            res.reason = f"thermal override dT={res.max_dT:.0f}C at cell {res.hot_cell}"
        elif best is not None and best.streak >= self.K:
            res.state = State.CONFIRMED
            res.reason = f"fused c={best.c:.2f} (c_v={best.c_v:.2f} s_T={best.s_T:.2f}) " \
                         f"for {best.streak} frames"
        else:
            cam_high = any(b.c_v >= self.suspect_cv for b in res.boxes)
            th_high = temps is not None and self.s_T(res.max_dT) >= self.suspect_sT
            if cam_high or th_high:
                res.state = State.SUSPECT
                if cam_high and th_high:
                    why = f"both high, building persistence {best.streak}/{self.K}" \
                        if best is not None and best.streak else "both high, regions disagree"
                elif cam_high:
                    b = max(res.boxes, key=lambda b: b.c_v)
                    why = f"camera only: c_v={b.c_v:.2f} s_T={b.s_T:.2f}"
                else:
                    why = f"thermal only: dT={res.max_dT:.0f}C at cell {res.hot_cell}"
                res.reason = why + stale
            else:
                res.reason = "no fire" + stale

        res.prev_state = self.state
        res.changed = res.state != self.state
        self.state = res.state
        return res
