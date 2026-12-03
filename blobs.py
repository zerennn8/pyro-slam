"""Per-blob fire scoring: flicker + white-hot core + persistence -> confidence."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Blob:
    box: tuple            # x, y, w, h
    area: int             # filled pixel count (holes included)
    s_flicker: float = 0.0
    s_core: float = 0.0
    s_persist: float = 0.0
    confidence: float = 0.0
    streak: int = 0


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter)


def center_dist(a, b):
    return np.hypot(a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2)


class BlobTracker:
    """Greedy matching across frames: IoU > iou_min OR centers within center_px.
    A blob unmatched for one frame loses its streak."""

    def __init__(self, iou_min, center_px):
        self.iou_min = iou_min
        self.center_px = center_px
        self.prev = []    # list of (box, streak)

    def update(self, boxes):
        cands = []
        for i, b in enumerate(boxes):
            for j, (pb, _) in enumerate(self.prev):
                o, d = iou(b, pb), center_dist(b, pb)
                if o > self.iou_min or d <= self.center_px:
                    cands.append((-o, d, i, j))   # best overlap first, then nearest
        cands.sort()
        streaks = [1] * len(boxes)
        used_new, used_old = set(), set()
        for _, _, i, j in cands:
            if i in used_new or j in used_old:
                continue
            streaks[i] = self.prev[j][1] + 1
            used_new.add(i)
            used_old.add(j)
        self.prev = list(zip(boxes, streaks))
        return streaks


class BlobAnalyzer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tracker = BlobTracker(cfg["blob"]["iou_match"], cfg["blob"]["center_match_px"])
        self.prev_mask = None
        self.core = None      # last frame's core mask (for --debug)

    def mask_and_hsv(self, frame):
        c = self.cfg
        k = c["filter"]["blur_kernel"]
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (k, k), 0), cv2.COLOR_BGR2HSV)
        h = c["hsv"]
        lo = np.array([h["h_min"], h["s_min"], h["v_min"]], np.uint8)
        hi = np.array([h["h_max"], h["s_max"], h["v_max"]], np.uint8)
        ok = c["filter"]["open_kernel"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))
        return cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, kernel), hsv

    def process(self, frame):
        """Return (mask, [Blob, ...]) for this frame."""
        b = self.cfg["blob"]
        mask, hsv = self.mask_and_hsv(frame)
        prev = self.prev_mask
        self.prev_mask = mask

        # The core (S<=80) can never be inside the fire mask (S>=120), so it is
        # counted over the blob's padded bounding box instead of the mask.
        core = self.core = cv2.inRange(hsv, np.array([0, 0, b["core_v_min"]], np.uint8),
                           np.array([179, b["core_s_max"], 255], np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs, contour_list = [], []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            fill = np.zeros((h, w), np.uint8)
            cv2.drawContours(fill, [cnt], -1, 255, cv2.FILLED, offset=(-x, -y))
            area = cv2.countNonZero(fill)
            if area < b["min_blob_area"]:
                continue

            if prev is None:
                s_flicker = 0.0
            else:
                changed = cv2.countNonZero(cv2.bitwise_xor(mask[y:y+h, x:x+w], prev[y:y+h, x:x+w]))
                s_flicker = min(1.0, (changed / area) / b["flicker_full"])

            px, py = int(w * b["core_pad"]), int(h * b["core_pad"])
            x0, y0 = max(x - px, 0), max(y - py, 0)
            x1, y1 = min(x + w + px, mask.shape[1]), min(y + h + py, mask.shape[0])
            core_px = cv2.countNonZero(core[y0:y1, x0:x1])
            s_core = min(1.0, core_px / (b["core_frac"] * area))

            blobs.append(Blob((x, y, w, h), area, s_flicker, s_core))
            contour_list.append(cnt)

        for blob, streak in zip(blobs, self.tracker.update([bl.box for bl in blobs])):
            w = b["weights"]
            blob.streak = streak
            blob.s_persist = min(1.0, streak / b["persist_frames"])
            blob.confidence = (w["flicker"] * blob.s_flicker + w["core"] * blob.s_core
                               + w["persist"] * blob.s_persist)
        return mask, blobs
