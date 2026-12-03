# Fire detection: camera + heat sensor double verification

A YOLO fire/smoke detector on the camera, cross-checked against an AMG8833 8x8 thermal
sensor over I2C. A fire is only confirmed when both sensors agree in the same place for
several frames, or when the heat sensor alone sees something very hot.

| State | Meaning | Output |
|---|---|---|
| CONFIRMED | fused `c = sqrt(c_v * s_T) >= 0.5` for 8 frames in one region, or any thermal cell > 60 C above the frame median | buzzer + LED |
| SUSPECT | only one sensor high (or both high but not yet 8 frames) | LED |
| CLEAR | otherwise | off |

All thresholds are in `config.yaml`.

## Files

- `fuse.py`: main program (camera + YOLO + thermal fusion, GPIO, event log)
- `fusion.py`: dT / s_T / fused confidence and the state machine
- `thermal.py`: AMG8833 driver, background reader thread, fake sensor, camera-to-thermal mapping
- `calibrate.py`: fit the camera-to-thermal mapping with a lighter held at 4 positions
- `overlay.py`: `--show` drawing (heatmap, grid, box labels, state banner)
- `fire_detect.py`, `detectors.py`, `blobs.py`: camera-only detectors (YOLO and HSV color)
- `tests/`: `python -m pytest tests`

## Setup

```bash
pip install opencv-python numpy pyyaml ultralytics huggingface_hub pytest
# on the Raspberry Pi also:
pip install smbus2 gpiozero
```

Check the sensor is on the bus (Pi): `sudo i2cdetect -y 1` should show `69`
(or `68` if AD_SELECT is tied to GND). Set `thermal.address` to match.

## Run

```bash
python thermal.py                                # print the thermal grid (Pi)
python calibrate.py                              # fit the camera-to-thermal mapping
python fuse.py                                   # run on the Pi
python fuse.py --show --no-gpio --fake-thermal   # laptop test with a synthetic hot spot
```

With `--show --fake-thermal`, click the video to place the hot spot, use `+`/`-` to change
its temperature, `a` for auto, `x` for none, `q` to quit. State changes are logged to
`logs/fusion_events.log`.
