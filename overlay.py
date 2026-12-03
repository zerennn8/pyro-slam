"""--show drawing: translucent thermal heatmap + grid over the camera feed, fused box labels,
state banner. Everything is drawn on a display frame `scale` times the processing frame."""
import cv2
import numpy as np

from fusion import State

STATE_COLORS = {State.CLEAR: (60, 170, 60), State.SUSPECT: (0, 170, 255),
                State.CONFIRMED: (0, 0, 230)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, org, color=(255, 255, 255), size=0.5, bg=(0, 0, 0)):
    """Text with a dark backing box so it reads over the heatmap."""
    (w, h), base = cv2.getTextSize(s, FONT, size, 1)
    x, y = org
    x = max(2, min(x, img.shape[1] - w - 3))   # keep labels of edge boxes on screen
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), bg, cv2.FILLED)
    cv2.putText(img, s, (x, y), FONT, size, color, 1, cv2.LINE_AA)


class ThermalOverlay:
    def __init__(self, cmap, proc_size, scale=2, alpha=0.4):
        self.cmap, self.scale, self.alpha = cmap, scale, alpha
        w, h = proc_size[0] * scale, proc_size[1] * scale
        self.size = (w, h)
        u = (np.arange(w, dtype=np.float32) + 0.5) / scale     # display px -> camera px
        v = (np.arange(h, dtype=np.float32) + 0.5) / scale
        col, row = cmap.to_thermal(u, v)
        # remap samples at integer coords = cell centers, so shift by half a cell
        self.map_x = np.tile((col - 0.5).astype(np.float32), (h, 1))
        self.map_y = np.tile((row - 0.5).astype(np.float32)[:, None], (1, w))
        inside_c = (col >= 0) & (col < cmap.cols)
        inside_r = (row >= 0) & (row < cmap.rows)
        self.inside = inside_r[:, None] & inside_c[None, :]

    def cam_to_disp(self, x, y):
        return int(round(x * self.scale)), int(round(y * self.scale))

    def cell_to_disp(self, col, row):
        return self.cam_to_disp(*self.cmap.to_camera(col, row))

    def draw_heatmap(self, view, temps, lo, hi):
        """Blend temps (colormapped over [lo, hi] C) onto view where the grid covers it."""
        norm = np.clip((temps - lo) / max(hi - lo, 1e-6), 0, 1)
        small = (norm * 255).astype(np.uint8)
        up = cv2.remap(small, self.map_x, self.map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
        color = cv2.applyColorMap(up, cv2.COLORMAP_INFERNO)
        blend = cv2.addWeighted(view, 1 - self.alpha, color, self.alpha, 0)
        view[self.inside] = blend[self.inside]

    def draw_grid(self, view, color=(170, 170, 170)):
        m = self.cmap
        for c in range(m.cols + 1):
            cv2.line(view, self.cell_to_disp(c, 0), self.cell_to_disp(c, m.rows), color, 1)
        for r in range(m.rows + 1):
            cv2.line(view, self.cell_to_disp(0, r), self.cell_to_disp(m.cols, r), color, 1)

    def draw_cell_values(self, view, temps, med):
        """dT per cell (debug)."""
        for r in range(temps.shape[0]):
            for c in range(temps.shape[1]):
                x, y = self.cell_to_disp(c + 0.15, r + 0.6)
                cv2.putText(view, f"{temps[r, c] - med:.0f}", (x, y), FONT, 0.35,
                            (255, 255, 255), 1, cv2.LINE_AA)

    def draw_cells_outline(self, view, cells, color):
        r0, r1, c0, c1 = cells
        cv2.rectangle(view, self.cell_to_disp(c0, r0), self.cell_to_disp(c1, r1), color, 1,
                      cv2.LINE_4)


def draw_fusion(ov, view, res, thermal, fcfg, extra_lines=(), debug=False):
    """Heatmap, boxes with c_v/s_T/c labels, hot-cell marker and the state banner."""
    K, cmin = fcfg["confirm_frames"], fcfg["confirm_c"]
    if thermal is not None:
        med = float(np.median(thermal.temps))
        ov.draw_heatmap(view, thermal.temps, med, med + fcfg["override_dT"])
        ov.draw_grid(view)
        if debug:
            ov.draw_cell_values(view, thermal.temps, med)
        if res.hot_cell is not None and res.max_dT >= fcfg["dT_min"]:
            r, c = res.hot_cell
            cv2.circle(view, ov.cell_to_disp(c + 0.5, r + 0.5), 6, (255, 255, 255), 2)

    for b in res.boxes:
        color = (0, 0, 255) if b.streak >= K else (0, 140, 255) if b.c >= cmin else (0, 255, 255)
        x, y, w, h = b.box
        p0, p1 = ov.cam_to_disp(x, y), ov.cam_to_disp(x + w, y + h)
        if b.cells is not None:
            ov.draw_cells_outline(view, b.cells, (255, 255, 0))
        cv2.rectangle(view, p0, p1, color, 2)
        label = f"c_v={b.c_v:.2f} s_T={b.s_T:.2f} c={b.c:.2f}"
        if b.streak:
            label += f" {min(b.streak, K)}/{K}"
        text(view, label, (p0[0], max(p0[1] - 5, 14)), color)

    # state banner, top-left corner
    bg = STATE_COLORS[res.state]
    (tw, th), _ = cv2.getTextSize(res.state.name, FONT, 0.9, 2)
    cv2.rectangle(view, (0, 0), (tw + 16, th + 16), bg, cv2.FILLED)
    cv2.putText(view, res.state.name, (8, th + 8), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    y = th + 34
    for line in [res.reason, *extra_lines]:
        text(view, line, (6, y), size=0.45)
        y += 18

    h = view.shape[0]
    if thermal is None:
        text(view, "THERMAL STALE", (6, h - 10), (0, 0, 255), 0.55)
    else:
        text(view, f"thermal med {np.median(thermal.temps):.1f}C  max dT {res.max_dT:.0f}C",
             (6, h - 10), size=0.45)
