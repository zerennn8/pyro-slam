"""Stage 2: YOLO fire/smoke detector (pretrained) with box persistence.

YOLO runs on every frame. It is NOT gated behind the HSV color filter, because
that filter misses yellow/orange flames. Instead an alarm needs a YOLO *fire*
box to persist for K frames, matched across frames by center distance.

TODO (Pi): export to NCNN for speed: YOLO(path).export(format="ncnn", imgsz=320).
TODO (optional): fine-tune in Colab on a Roboflow fire/smoke dataset.
"""
import os
from dataclasses import dataclass

from blobs import BlobTracker

LABELS = {0: "smoke", 1: "fire"}   # class ids of rabahdev/fire-smoke-yolov8n


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple        # x, y, w, h


class YoloDetector:
    def __init__(self, cfg):
        from ultralytics import YOLO  # heavy import; only when this detector is used
        path = cfg["weights"]
        if not os.path.exists(path):
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=cfg["hf_repo"], filename=cfg["hf_file"],
                                   local_dir=os.path.dirname(path) or ".")
        self.model = YOLO(path)
        self.imgsz, self.conf = cfg["imgsz"], cfg["conf"]
        # Center-distance matching only: IoU threshold of 1.0 can never be exceeded.
        self.tracker = BlobTracker(iou_min=1.0, center_px=cfg["center_match_px"])
        self.persist_frames = cfg["persist_frames"]
        self.fire_streaks = []

    def detect(self, frame):
        """Run YOLO on one frame; return a list of Detection (fire and smoke)."""
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        dets = []
        for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(),
                                          res.boxes.cls.tolist()):
            dets.append(Detection(LABELS.get(int(k), str(int(k))), c,
                                  (int(x1), int(y1), int(x2 - x1), int(y2 - y1))))
        fires = [d for d in dets if d.label == "fire"]
        self.fire_streaks = self.tracker.update([d.box for d in fires])
        self._fires = fires
        return dets

    def alarm(self):
        """True if any fire box has persisted for K frames (smoke never alarms)."""
        return any(s >= self.persist_frames for s in self.fire_streaks)

    def streak_of(self, det):
        """Persistence streak for a fire detection from the latest detect() call."""
        for d, s in zip(self._fires, self.fire_streaks):
            if d is det:
                return s
        return 0
