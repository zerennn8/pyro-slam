import math
import os
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from calibrate import KEYS, save_calibration  # noqa: E402
from fusion import FusionEngine, State  # noqa: E402
from thermal import (CamThermalMap, FakeAMG8833, ThermalFrame, ThermalReader,  # noqa: E402
                     decode_pixels, hot_spot, orient)

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
FCFG = CFG["fusion"]
CMAP = CamThermalMap(8 / 320, 0, 8 / 240, 0)     # 40 x 30 px per cell


def det(box, conf):
    return SimpleNamespace(box=box, conf=conf)


def frame(hot=None, dT=0.0, seq=1, ambient=22.0):
    t = np.full((8, 8), ambient, np.float32)
    if hot is not None:
        t[hot] += dT
    return ThermalFrame(t, time.monotonic(), seq)


# ------------------------------------------------------------------ thermal

def test_decode_pixels_twos_complement_quarter_degree():
    vals = [100, 0x0FFF, 0x0800, 0] + [0] * 60   # 25.0, -0.25, -512, 0
    raw = b"".join(int(v).to_bytes(2, "little") for v in vals)
    t = decode_pixels(raw)
    assert t.shape == (8, 8)
    assert t[0, :4].tolist() == [25.0, -0.25, -512.0, 0.0]


def test_orient():
    a = np.arange(4).reshape(2, 2)
    assert orient(a, flip_h=True).tolist() == [[1, 0], [3, 2]]
    assert orient(a, rotate=90).tolist() == [[2, 0], [3, 1]]   # clockwise


def test_reader_staleness_and_rate():
    r = ThermalReader(FakeAMG8833(seed=0), hz=10, stale_s=0.5).start()
    try:
        time.sleep(0.45)
        f = r.latest()
        assert f is not None and 3 <= f.seq <= 6
        assert r.latest(now=f.t + 0.49) is f
        assert r.latest(now=f.t + 0.51) is None
    finally:
        r.stop()


def test_fake_spot_lands_where_set():
    s = FakeAMG8833(noise=0, seed=0)
    s.set_spot(5.5, 2.5, 50)
    t = s.read()
    assert np.unravel_index(t.argmax(), t.shape) == (2, 5)
    col, row, dT = hot_spot(t)
    assert abs(col - 5.5) < 0.05 and abs(row - 2.5) < 0.05 and dT == pytest.approx(50, abs=0.5)


# ------------------------------------------------------------------ calibration

def test_box_cells():
    assert CMAP.box_cells((40, 30, 40, 30)) == (1, 2, 1, 2)           # exactly one cell
    assert CMAP.box_cells((50, 35, 40, 30)) == (1, 3, 1, 3)           # straddles 2x2
    assert CMAP.box_cells((300, 220, 100, 100)) == (7, 8, 7, 8)       # clipped
    assert CMAP.box_cells((400, 10, 20, 20)) is None                  # off-grid
    assert CMAP.box_cells((45, 35, 2, 2)) == (1, 2, 1, 2)             # tiny box -> >=1 cell


def test_fit_recovers_mapping_from_four_points():
    true = CamThermalMap(0.021, 0.6, 0.037, -0.4)
    cam = [(64, 48), (256, 48), (256, 192), (64, 192)]
    th = [true.to_thermal(x, y) for x, y in cam]
    p, res = CamThermalMap.fit(cam, th)
    assert p["scale_x"] == pytest.approx(0.021) and p["offset_x"] == pytest.approx(0.6)
    assert p["scale_y"] == pytest.approx(0.037) and p["offset_y"] == pytest.approx(-0.4)
    assert res.max() < 1e-9


def test_fit_rejects_degenerate_points():
    with pytest.raises(ValueError):
        CamThermalMap.fit([(10, 10), (10, 50)], [(1, 1), (1, 3)])


def test_fake_calibration_round_trip():
    """What calibrate.py --fake-thermal does: place the fake lighter via a truth map, find it."""
    true = CamThermalMap(0.022, 0.5, 0.036, -0.3)
    s = FakeAMG8833(noise=0, seed=0)
    cam, th = [(64, 48), (256, 48), (256, 192), (64, 192)], []
    for x, y in cam:
        s.set_spot(*true.to_thermal(x, y), 50)
        th.append(hot_spot(s.read())[:2])
    p, res = CamThermalMap.fit(cam, th)
    assert res.max() < 0.25                       # sub-cell accuracy
    assert p["scale_x"] == pytest.approx(0.022, rel=0.1)


def test_save_calibration_keeps_comments(tmp_path):
    path = tmp_path / "config.yaml"
    shutil.copy(os.path.join(ROOT, "config.yaml"), path)
    before = path.read_text()
    params = dict(zip(KEYS, (0.0213, 0.55, 0.0371, -0.42)))
    save_calibration(str(path), params)
    after = path.read_text()
    c = yaml.safe_load(after)
    assert c["calibration"] == params
    assert c["fusion"] == CFG["fusion"] and c["yolo"] == CFG["yolo"]
    assert after.count("#") == before.count("#")


# ------------------------------------------------------------------ fusion

def engine(**over):
    return FusionEngine({**FCFG, **over}, CMAP)


def test_s_T_and_fused_confidence():
    e = engine()
    assert e.s_T(5) == 0 and e.s_T(10) == 0 and e.s_T(25) == 0.5 and e.s_T(40) == 1 and e.s_T(90) == 1
    assert e.s_T(float("nan")) == 0
    # box over cell (1,1), cell is 31 C above the median -> s_T = 0.7
    r = e.update([det((40, 30, 40, 30), 0.82)], frame((1, 1), 31))
    b = r.boxes[0]
    assert b.dT == pytest.approx(31) and b.s_T == pytest.approx(0.7)
    assert b.c == pytest.approx(math.sqrt(0.82 * 0.7))


def test_confirmed_needs_K_frames_in_same_region():
    e = engine()
    th = frame((1, 1), 35)
    states = [e.update([det((40 + i % 2, 30, 40, 30), 0.8)], th).state for i in range(8)]
    assert states[:7] == [State.SUSPECT] * 7
    assert states[7] == State.CONFIRMED
    # region jumps far away -> streak restarts
    assert e.update([det((250, 180, 40, 30), 0.8)], frame((6, 6), 35)).state == State.SUSPECT


def test_suspect_camera_only_and_thermal_only():
    e = engine()
    r = e.update([det((40, 30, 40, 30), 0.9)], frame())             # cold scene
    assert r.state == State.SUSPECT and "camera only" in r.reason
    r = engine().update([], frame((4, 4), 30))                       # hot, no box
    assert r.state == State.SUSPECT and "thermal only" in r.reason


def test_clear_when_both_low():
    r = engine().update([det((40, 30, 40, 30), 0.4)], frame((1, 1), 12))
    assert r.state == State.CLEAR


def test_override_without_camera_box():
    e = engine()
    r = e.update([], frame((3, 3), 61))
    assert r.state == State.CONFIRMED and "override" in r.reason
    assert e.update([], frame((3, 3), 59, seq=2)).state == State.SUSPECT


def test_override_frames_count_thermal_frames_not_camera_frames():
    e = engine(override_frames=2)
    th = frame((3, 3), 70, seq=1)
    assert e.update([], th).state == State.SUSPECT
    assert e.update([], th).state == State.SUSPECT        # same thermal frame again
    assert e.update([], frame((3, 3), 70, seq=2)).state == State.CONFIRMED


def test_stale_thermal_never_confirms_from_camera():
    e = engine()
    for _ in range(20):
        r = e.update([det((40, 30, 40, 30), 0.95)], None)
    assert r.state == State.SUSPECT and "stale" in r.reason and r.boxes[0].c == 0


def test_change_flag_and_prev_state():
    e = engine()
    r1 = e.update([], frame((3, 3), 70))
    assert r1.changed and r1.prev_state == State.CLEAR
    r2 = e.update([], frame((3, 3), 70, seq=2))
    assert not r2.changed
