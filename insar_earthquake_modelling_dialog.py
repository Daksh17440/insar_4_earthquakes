# -*- coding: utf-8 -*-
"""
/***************************************************************************
 insar_earthquake_modellingDialog  —  v0.2
 QGIS plugin: InSAR forward modelling (Okada 1985)
 Copyright (C) 2026 Daksh17440  •  GPL-2.0-or-later
 ***************************************************************************/

UI layout (v0.1) — matches wireframe sketch:
  ┌─────────────────────────────────────────────────────────────────────┐
  │  TOP BAR: title | sliders (strike/dip/rake/length/slip/depth)       │
  │           | interferogram dropdown | fault-info labels               │
  ├──────┬──────────────────────────┬──────────────────────────────────┤
  │      │  Canvas 1: Interferogram │  Canvas 2: Forward Model (Okada) │
  │ Side │  (zoom toolbar below)    │  (zoom toolbar below)            │
  │ bar  │                          │                                  │
  │ ✏   │                          │                                  │
  │ Draw ├──────────────────────────┴──────────────────────────────────┤
  │      │  Status bar                                                 │
  │ 💾   │                                                              │
  │ Save │                                                              │
  └──────┴──────────────────────────────────────────────────────────────┘

Both canvases expand equally when the dock is resized (QSplitter, stretch=1).
Each canvas has its own matplotlib NavigationToolbar (zoom/pan/home/save).

Backend unchanged — only _build_ui(), _connect_signals(), and _render()
layout are touched.  All Okada math, map tool, export logic are verbatim.
"""

import math
import os
import numpy as np
from scipy import ndimage

from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor
from qgis.PyQt.QtWidgets import (
    QDockWidget, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QSlider, QDoubleSpinBox, QPushButton,
    QSizePolicy, QFrame, QComboBox, QSplitter,
    QFileDialog, QSpinBox, QDialog, QDialogButtonBox
)
from qgis.gui import QgsMapToolEmitPoint, QgsRubberBand
from qgis.core import (
    QgsWkbTypes, QgsPointXY, QgsRasterLayer, QgsProject, QgsRectangle,
    QgsDistanceArea, QgsCoordinateTransform
)

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ======================================================================
#  Constants  (unchanged)
# ======================================================================

_INCIDENCE_DEG = 38.0
_HEADING_DEG = -13.0
_WAVELENGTH_M = 0.0556
_GRID_N = 400
_GRID_MARGIN = 2.0
_PHASOR_SIGMA = 0.9
_SNAP_PX = 12


# ======================================================================
#  Coordinate helpers  (unchanged)
# ======================================================================

def _rotate_to_fault_frame(X, Y, strike_deg):
    a = math.radians(90.0 - strike_deg)
    ca, sa = math.cos(a), math.sin(a)
    return X * ca + Y * sa, -X * sa + Y * ca


def _rotate_disp_to_geo(ux_f, uy_f, strike_deg):
    a = math.radians(90.0 - strike_deg)
    ca, sa = math.cos(a), math.sin(a)
    return ux_f * ca - uy_f * sa, ux_f * sa + uy_f * ca


# ======================================================================
#  Okada (1985)  (unchanged)
# ======================================================================

def _okada85(x, y, depth, dip, length, width, rake, slip, nu=0.25):
    d = math.radians(dip)
    r = math.radians(rake)
    cd = math.cos(d)
    sd = math.sin(d)
    U1 = slip * math.cos(r)
    U2 = slip * math.sin(r)
    p = y * cd + depth * sd

    def ch(f, xi, eta):
        term1 = f(xi, eta) - f(xi, eta - width)
        term2 = f(xi - length, eta) - f(xi - length, eta - width)
        return term1 - term2

    def ux_ss(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(xi) < 1e-10, 0., xi * q / (R * (R + eta) + 1e-30))
            B = np.where(np.abs(R + xi) < 1e-10, 0., np.arctan2(xi * eta, q * R))
        return -U1 / (2 * math.pi) * (A + B)

    def uy_ss(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        ytil = eta * cd + q * sd
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(R + xi) < 1e-10, 0., ytil * q / (R * (R + xi) + 1e-30))
            B = np.where(np.abs(R + eta) < 1e-10, 0., cd / (R + eta + 1e-30))
        return -U1 / (2 * math.pi) * (A + B)

    def uz_ss(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        dtil = eta * sd - q * cd
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(R + xi) < 1e-10, 0., dtil * q / (R * (R + xi) + 1e-30))
            B = np.where(np.abs(R + eta) < 1e-10, 0., sd / (R + eta + 1e-30))
        return -U1 / (2 * math.pi) * (A + B)

    def ux_ds(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(R + eta) < 1e-10, 0., q / (R * (R + eta) + 1e-30))
        return -U2 / (2 * math.pi) * A

    def uy_ds(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        ytil = eta * cd + q * sd
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(R + xi) < 1e-10, 0., ytil * q / (R * (R + xi) + 1e-30))
            B = np.where(np.abs(R + eta) < 1e-10, 0., cd * (1. - nu) / (R + eta + 1e-30))
            C = cd / R
        return -U2 / (2 * math.pi) * (A + B - C)

    def uz_ds(xi, eta):
        q = y * sd - depth * cd
        R = np.sqrt(xi**2 + eta**2 + q**2)
        dtil = eta * sd - q * cd
        with np.errstate(divide='ignore', invalid='ignore'):
            A = np.where(np.abs(R + xi) < 1e-10, 0., dtil * q / (R * (R + xi) + 1e-30))
            B = np.where(np.abs(R + eta) < 1e-10, 0., sd * (1. - nu) / (R + eta + 1e-30))
            C = sd / R
        return -U2 / (2 * math.pi) * (A + B - C)

    return (ch(ux_ss, x, p) + ch(ux_ds, x, p),
            ch(uy_ss, x, p) + ch(uy_ds, x, p),
            ch(uz_ss, x, p) + ch(uz_ds, x, p))


# ======================================================================
#  Phasor smoother  (unchanged)
# ======================================================================

def _smooth_wrapped(w, sigma=_PHASOR_SIGMA):
    ph = np.exp(1j * w)
    r_flt = ndimage.gaussian_filter(ph.real, sigma)
    i_flt = ndimage.gaussian_filter(ph.imag, sigma)
    return np.angle(r_flt + 1j * i_flt)


# ======================================================================
#  Forward model  (unchanged)
# ======================================================================

def _forward_model(strike_deg, dip_deg, length_m, width_m,
                   depth_m, rake_deg, slip_m, n=_GRID_N):
    grid_half_m = max(length_m, width_m) * _GRID_MARGIN
    ext_km = grid_half_m / 1000.0

    lin = np.linspace(-grid_half_m, grid_half_m, n)
    X_geo, Y_geo = np.meshgrid(lin, lin)

    x_f, y_f = _rotate_to_fault_frame(X_geo, Y_geo, strike_deg)

    ux_f, uy_f, uz = _okada85(
        x=x_f + length_m / 2.0, y=y_f, depth=depth_m, dip=dip_deg,
        length=length_m, width=width_m, rake=rake_deg, slip=slip_m)

    ux_E, uy_N = _rotate_disp_to_geo(ux_f, uy_f, strike_deg)

    theta = math.radians(_INCIDENCE_DEG)
    alpha = math.radians(_HEADING_DEG)
    st, ct = math.sin(theta), math.cos(theta)
    sa, ca = math.sin(alpha), math.cos(alpha)
    d_los = (-st * ca) * ux_E + (st * sa) * uy_N + ct * uz

    phase_raw = (4. * math.pi / _WAVELENGTH_M) * d_los
    wrapped = _smooth_wrapped((phase_raw + math.pi) % (2. * math.pi) - math.pi)

    half_L_km = length_m / 2000.0
    sin_s = math.sin(math.radians(strike_deg))
    cos_s = math.cos(math.radians(strike_deg))
    trace_x = np.array([-half_L_km * sin_s, half_L_km * sin_s])
    trace_y = np.array([-half_L_km * cos_s, half_L_km * cos_s])

    return wrapped, ext_km, trace_x, trace_y


# ======================================================================
#  Self-verification  (unchanged)
# ======================================================================

def _verify_trace():
    width_m = 15000 / math.sin(math.radians(39))

    _, ext, tx, ty = _forward_model(0, 39, 30000, width_m, 5000, -88, 0.9)
    assert abs(tx[0]) < 1e-9 and abs(tx[1]) < 1e-9
    assert abs(ty[1] - ty[0] - 30.0) < 0.01
    print("  VERIFY trace strike=0  (N-striking): PASS")

    _, ext, tx, ty = _forward_model(90, 39, 30000, width_m, 5000, -88, 0.9)
    assert abs(ty[0]) < 1e-9 and abs(ty[1]) < 1e-9
    assert abs(tx[1] - tx[0] - 30.0) < 0.01
    print("  VERIFY trace strike=90 (E-striking): PASS")

    for lkm in [1, 10, 50, 100, 200]:
        _, ext, tx, ty = _forward_model(
            45, 39, lkm * 1000, width_m, 5000, -88, 0.9)
        span = math.sqrt((tx[1] - tx[0])**2 + (ty[1] - ty[0])**2)
        assert abs(span - lkm) < 0.001
    print("  VERIFY trace length (1,10,50,100,200 km): PASS")

    for lkm in [1, 10, 50, 200]:
        _, ext, tx, ty = _forward_model(
            144, 39, lkm * 1000, width_m, 5000, -88, 0.9)
        max_coord = max(abs(tx).max(), abs(ty).max())
        assert max_coord <= ext + 1e-9
    print("  VERIFY trace inside display extent (all lengths): PASS")

    _, _, tx1, ty1 = _forward_model(45, 39, 10000, width_m, 5000, -88, 0.9)
    _, _, tx5, ty5 = _forward_model(45, 39, 50000, width_m, 5000, -88, 0.9)
    span1 = math.sqrt((tx1[1] - tx1[0])**2 + (ty1[1] - ty1[0])**2)
    span5 = math.sqrt((tx5[1] - tx5[0])**2 + (ty5[1] - ty5[0])**2)
    assert abs(span5 / span1 - 5.0) < 0.01
    print("  VERIFY trace proportional to length (10→50km = 5x): PASS")

    n_c = 300
    half_c = 60000.0
    lin_c = np.linspace(-half_c, half_c, n_c)
    xg, yg = np.meshgrid(lin_c, lin_c)
    _, _, uz_c = _okada85(
        x=xg + 10000.0, y=yg,
        depth=5000, dip=60, length=20000, width=15000, rake=-90, slip=1.0)
    col_w = np.abs(uz_c).sum(axis=0)
    cx_km = float(np.sum(col_w * lin_c) / np.sum(col_w)) / 1000.0
    assert abs(cx_km) < 1.0
    print(
        f"  VERIFY deformation along-strike centroid = {cx_km:.3f}km ≈ 0: PASS")

    for s in [0, 45, 90, 135, 180, 225, 270, 315]:
        _, ext, tx, ty = _forward_model(s, 39, 20000, width_m, 5000, -88, 0.9)
        dx = tx[1] - tx[0]
        dy = ty[1] - ty[0]
        actual_bearing = (math.degrees(math.atan2(dx, dy)) + 360) % 360
        expected = s % 360
        diff = abs(actual_bearing - expected)
        diff = min(diff, 360 - diff)
        assert diff < 0.01
    print("  VERIFY trace bearing matches strike (0..315°): PASS")

    return True


print("=== FaultTrace self-verification ===")
_verify_trace()
print("=== All trace checks passed ===\n")


# ======================================================================
#  Fault classifier  (unchanged)
# ======================================================================

def _fault_type(rake_deg):
    r = rake_deg % 360
    if r > 180:
        r -= 360
    if -20 <= r <= 20:
        return "Left-Lateral Strike-Slip"
    if r >= 160 or r <= -160:
        return "Right-Lateral Strike-Slip"
    if 70 <= r <= 110:
        return "Reverse (Thrust)"
    if -110 <= r <= -70:
        return "Normal"
    if 20 < r < 70:
        return "Oblique Left-Lateral / Reverse"
    if 110 < r < 160:
        return "Oblique Right-Lateral / Reverse"
    if -70 < r < -20:
        return "Oblique Left-Lateral / Normal"
    return "Oblique Right-Lateral / Normal"


# ======================================================================
#  Raster reader  (unchanged)
# ======================================================================

def _read_raster_phase(layer, bbox, out_w=400, out_h=400):
    if not layer.isValid():
        return None
    provider = layer.dataProvider()
    if provider.bandCount() == 0:
        return None

    def read_band(idx):
        block = provider.block(idx, bbox, out_w, out_h)
        arr = np.zeros((out_h, out_w), dtype=np.float32)
        if block is None:
            return arr
        for row in range(out_h):
            for col in range(out_w):
                if block.isNoData(row, col):
                    arr[row, col] = np.nan
                else:
                    arr[row, col] = block.value(row, col)
        return arr

    b1 = read_band(1)

    if provider.bandCount() >= 3:
        b2 = read_band(2)
        b3 = read_band(3)
        c1 = 0.299 * np.nan_to_num(b1)
        c2 = 0.587 * np.nan_to_num(b2)
        c3 = 0.114 * np.nan_to_num(b3)
        lum = c1 + c2 + c3
        b1 = np.where(np.isnan(b1), np.nan, lum)

    with np.errstate(invalid='ignore'):
        lo = float(np.nanmin(b1))
        hi = float(np.nanmax(b1))
        if hi == lo or np.isnan(lo):
            return np.zeros((out_h, out_w), dtype=np.float32)
        return ((b1 - lo) / (hi - lo) * 2. * math.pi - math.pi).astype(np.float32)


# ======================================================================
#  Map tool  (unchanged)
# ======================================================================

class FaultEditTool(QgsMapToolEmitPoint):
    def __init__(self, canvas, on_update):
        super().__init__(canvas)
        self._on_update = on_update
        self._pt1 = self._pt2 = self._drag = self._drag_anchor = None
        self._phase = "draw"

        self._rb = QgsRubberBand(canvas, QgsWkbTypes.LineGeometry)
        self._rb.setColor(QColor(255, 80, 0))
        self._rb.setWidth(3)

        self._h1 = QgsRubberBand(canvas, QgsWkbTypes.PointGeometry)
        self._h1.setColor(QColor(255, 200, 0))
        self._h1.setIcon(QgsRubberBand.ICON_CIRCLE)
        self._h1.setIconSize(10)

        self._h2 = QgsRubberBand(canvas, QgsWkbTypes.PointGeometry)
        self._h2.setColor(QColor(255, 200, 0))
        self._h2.setIcon(QgsRubberBand.ICON_CIRCLE)
        self._h2.setIconSize(10)

    def _px_dist(self, a, b):
        pa = self.toCanvasCoordinates(a)
        pb = self.toCanvasCoordinates(b)
        return math.sqrt((pa.x() - pb.x())**2 + (pa.y() - pb.y())**2)

    def _mid(self):
        return QgsPointXY((self._pt1.x() + self._pt2.x()) / 2,
                          (self._pt1.y() + self._pt2.y()) / 2)

    def _redraw(self):
        self._rb.reset(QgsWkbTypes.LineGeometry)
        self._rb.addPoint(self._pt1)
        self._rb.addPoint(self._pt2)
        self._rb.show()
        self._h1.reset(QgsWkbTypes.PointGeometry)
        self._h1.addPoint(self._pt1)
        self._h1.show()
        self._h2.reset(QgsWkbTypes.PointGeometry)
        self._h2.addPoint(self._pt2)
        self._h2.show()

    def canvasPressEvent(self, e):
        pt = self.toMapCoordinates(e.pos())
        if self._phase == "draw":
            if self._pt1 is None:
                self._pt1 = pt
                self._rb.reset(QgsWkbTypes.LineGeometry)
                self._rb.addPoint(pt)
            else:
                self._pt2 = pt
                self._phase = "edit"
                self._redraw()
                self._on_update(self._pt1, self._pt2)
            return
        if self._px_dist(pt, self._pt1) <= _SNAP_PX:
            self._drag = "pt1"
        elif self._px_dist(pt, self._pt2) <= _SNAP_PX:
            self._drag = "pt2"
        elif self._px_dist(pt, self._mid()) <= _SNAP_PX * 1.5:
            self._drag = "mid"
            self._drag_anchor = pt
        else:
            self._drag = None

    def canvasMoveEvent(self, e):
        pt = self.toMapCoordinates(e.pos())
        if self._phase == "draw" and self._pt1 is not None:
            self._rb.reset(QgsWkbTypes.LineGeometry)
            self._rb.addPoint(self._pt1)
            self._rb.addPoint(pt)
            return
        if self._phase == "edit" and self._drag is not None:
            if self._drag == "pt1":
                self._pt1 = pt
            elif self._drag == "pt2":
                self._pt2 = pt
            elif self._drag == "mid":
                dx = pt.x() - self._drag_anchor.x()
                dy = pt.y() - self._drag_anchor.y()
                self._pt1 = QgsPointXY(self._pt1.x() + dx, self._pt1.y() + dy)
                self._pt2 = QgsPointXY(self._pt2.x() + dx, self._pt2.y() + dy)
                self._drag_anchor = pt
            self._redraw()

    def canvasReleaseEvent(self, e):
        if self._phase == "edit" and self._drag is not None:
            self._on_update(self._pt1, self._pt2)
        self._drag = None
        self._drag_anchor = None

    def deactivate(self):
        super().deactivate()

    def activate(self):
        super().activate()
        if self._pt1 is not None and self._pt2 is not None:
            self._redraw()
        elif self._pt1 is not None:
            self._rb.reset(QgsWkbTypes.LineGeometry)
            self._rb.addPoint(self._pt1)

    def clear(self):
        self._pt1 = self._pt2 = self._drag = None
        self._phase = "draw"
        self._rb.reset()
        self._h1.reset()
        self._h2.reset()


# ======================================================================
#  DPI picker dialog  (unchanged)
# ======================================================================

class _DpiDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export DPI")
        self.setFixedSize(260, 90)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Resolution (DPI):"))
        self._spin = QSpinBox()
        self._spin.setRange(72, 1200)
        self._spin.setValue(300)
        self._spin.setSingleStep(50)
        row.addWidget(self._spin)
        layout.addLayout(row)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def dpi(self):
        return self._spin.value()


# ======================================================================
#  Main dock widget  — UI completely rewritten to match wireframe
# ======================================================================

class insar_earthquake_modellingDialog(QDockWidget):

    _DEFAULTS = dict(strike=144, dip=39, length=10.0,
                     rake=-88, slip=0.9, depth=5.0)

    def __init__(self, iface, parent=None):
        super().__init__("InSAR Forward Modelling", parent)
        self.iface = iface
        self._map_tool = None
        self._cbar1 = None   # colorbar for interferogram canvas
        self._cbar2 = None   # colorbar for model canvas
        self._sel_layer = None
        self._drawn_mid = None
        self._last_trace_x = self._last_trace_y = None
        self._last_params = self._last_width_m = None

        area_h = Qt.RightDockWidgetArea | Qt.LeftDockWidgetArea
        area_v = Qt.TopDockWidgetArea | Qt.BottomDockWidgetArea
        self.setAllowedAreas(area_h | area_v)

        self.setMinimumWidth(600)
        self.setMinimumHeight(420)
        self._build_ui()
        self._connect_signals()
        self._refresh_layer_list()
        self._render()

    # ------------------------------------------------------------------
    # UI  (complete rewrite to match wireframe)
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(4, 4, 4, 4)
        root_layout.setSpacing(4)

        # ==============================================================
        # TOP BAR — controls strip
        # ==============================================================
        top_bar = QFrame()
        top_bar.setFrameShape(QFrame.StyledPanel)
        top_bar.setFrameShadow(QFrame.Sunken)
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(6, 4, 6, 4)
        top_layout.setSpacing(8)

        # ── Fault info group ──────────────────────────────────────────
        info_frame = QFrame()
        info_frame.setFrameShape(QFrame.StyledPanel)
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(4, 2, 4, 2)
        info_layout.setSpacing(1)
        self._lbl_fault_type = QLabel("Normal Fault")
        self._lbl_fault_type.setStyleSheet("font-weight: bold;")
        self._lbl_mw = QLabel("Fault Magnitude  —")
        self._lbl_m0 = QLabel("Fault Moment  —")
        info_layout.addWidget(self._lbl_fault_type)
        info_layout.addWidget(self._lbl_mw)
        info_layout.addWidget(self._lbl_m0)
        top_layout.addWidget(info_frame)

        sep0 = QFrame()
        sep0.setFrameShape(QFrame.VLine)
        sep0.setFrameShadow(QFrame.Sunken)
        top_layout.addWidget(sep0)

        # ── Interferogram selector ────────────────────────────────────
        ifg_vbox = QVBoxLayout()
        ifg_vbox.setSpacing(2)
        ifg_vbox.setContentsMargins(0, 0, 0, 0)
        lbl_ifg = QLabel("Interferogram:")
        ifg_row = QHBoxLayout()
        ifg_row.setSpacing(2)
        self._layer_combo = QComboBox()
        self._layer_combo.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._layer_combo.setToolTip(
            "Select the wrapped interferogram raster.\n"
            "Shown with the same HSV palette as the model.")
        self._btn_refresh = QPushButton("↺")
        self._btn_refresh.setFixedWidth(24)
        self._btn_refresh.setToolTip("Refresh layer list")
        ifg_row.addWidget(self._layer_combo)
        ifg_row.addWidget(self._btn_refresh)
        ifg_vbox.addWidget(lbl_ifg)
        ifg_vbox.addLayout(ifg_row)
        top_layout.addLayout(ifg_vbox)

        sep1 = QFrame()
        sep1.setFrameShape(QFrame.VLine)
        sep1.setFrameShadow(QFrame.Sunken)
        top_layout.addWidget(sep1)

        # ── Sliders grid ──────────────────────────────────────────────
        self._sliders = {}
        self._spinboxes = {}

        slider_defs = [
            ("Strike", "°", "strike", 0, 360,
             1.0, 0, self._DEFAULTS["strike"]),
            ("Dip", "°", "dip", 1, 89,
             1.0, 0, self._DEFAULTS["dip"]),
            ("Rake", "°", "rake", -180, 180,
             1.0, 0, self._DEFAULTS["rake"]),
            ("Length", "km", "length", 1, 200,
             10.0, 1, self._DEFAULTS["length"]),
            ("Slip", "m", "slip", 0.1, 20.0,
             100.0, 2, self._DEFAULTS["slip"]),
            ("Depth", "km", "depth", 0.5, 40.0,
             10.0, 1, self._DEFAULTS["depth"]),
        ]

        sg = QGridLayout()
        sg.setContentsMargins(0, 0, 0, 0)
        sg.setHorizontalSpacing(6)
        sg.setVerticalSpacing(2)

        for col, (lbl_text, unit, key, mn, mx, scale, dec, default) in enumerate(slider_defs):
            hdr = QLabel(f"{lbl_text} ({unit})")
            hdr.setAlignment(Qt.AlignCenter)
            sg.addWidget(hdr, 0, col)

            sld = QSlider(Qt.Horizontal)
            sld.setRange(int(mn * scale), int(mx * scale))
            sld.setValue(int(default * scale))
            sld.setFixedHeight(16)
            sld._scale = scale
            sg.addWidget(sld, 1, col)

            spn = QDoubleSpinBox()
            spn.setRange(mn, mx)
            spn.setDecimals(dec)
            spn.setValue(default)
            spn.setSuffix(f" {unit}")
            spn.setFixedHeight(22)
            sg.addWidget(spn, 2, col)

            self._sliders[key] = sld
            self._spinboxes[key] = spn

        top_layout.addLayout(sg, stretch=1)
        root_layout.addWidget(top_bar)

        # ==============================================================
        # BODY — sidebar + two canvases
        # ==============================================================
        body_layout = QHBoxLayout()
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(4)

        # ── Left action sidebar ────────────────────────────────────────
        sidebar = QFrame()
        sidebar.setFrameShape(QFrame.StyledPanel)
        sidebar.setFrameShadow(QFrame.Raised)
        sidebar.setFixedWidth(36)
        sidebar_layout = QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(2, 4, 2, 4)
        sidebar_layout.setSpacing(4)

        self._btn_draw = QPushButton("Draw\nFault\nTrace")
        self._btn_draw.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)
        self._btn_draw.setFixedWidth(30)
        self._btn_draw.setToolTip(
            "Click twice on the map to place the fault trace.\n"
            "Drag endpoints or midpoint to adjust.\n"
            "Click again to draw a new trace.")

        self._btn_export = QPushButton("Save\nPNG")
        self._btn_export.setSizePolicy(
            QSizePolicy.Fixed, QSizePolicy.Expanding)
        self._btn_export.setFixedWidth(30)
        self._btn_export.setToolTip(
            "Side-by-side PNG: interferogram | model, metrics below.")

        sidebar_layout.addWidget(self._btn_draw, stretch=1)
        sidebar_layout.addWidget(self._btn_export, stretch=1)
        body_layout.addWidget(sidebar)

        # ── Two canvas panels in a horizontal splitter ─────────────────
        canvas_splitter = QSplitter(Qt.Horizontal)
        canvas_splitter.setHandleWidth(4)
        canvas_splitter.setChildrenCollapsible(False)

        # Canvas 1 — Interferogram
        self._fig1 = Figure(tight_layout=True)
        self._ax1 = self._fig1.add_subplot(111)
        self._canvas1 = FigureCanvas(self._fig1)
        self._canvas1.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._toolbar1 = NavigationToolbar(self._canvas1, None)

        panel1 = QFrame()
        panel1.setFrameShape(QFrame.StyledPanel)
        panel1.setFrameShadow(QFrame.Sunken)
        p1_layout = QVBoxLayout(panel1)
        p1_layout.setContentsMargins(2, 2, 2, 2)
        p1_layout.setSpacing(2)
        lbl_c1 = QLabel("Interferogram")
        lbl_c1.setStyleSheet("font-weight: bold;")
        p1_layout.addWidget(lbl_c1)
        p1_layout.addWidget(self._canvas1, stretch=1)
        p1_layout.addWidget(self._toolbar1)
        canvas_splitter.addWidget(panel1)

        # Canvas 2 — Forward model
        self._fig2 = Figure(tight_layout=True)
        self._ax2 = self._fig2.add_subplot(111)
        self._canvas2 = FigureCanvas(self._fig2)
        self._canvas2.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._toolbar2 = NavigationToolbar(self._canvas2, None)

        panel2 = QFrame()
        panel2.setFrameShape(QFrame.StyledPanel)
        panel2.setFrameShadow(QFrame.Sunken)
        p2_layout = QVBoxLayout(panel2)
        p2_layout.setContentsMargins(2, 2, 2, 2)
        p2_layout.setSpacing(2)
        lbl_c2 = QLabel("Forward Model  (Okada 1985)")
        lbl_c2.setStyleSheet("font-weight: bold;")
        p2_layout.addWidget(lbl_c2)
        p2_layout.addWidget(self._canvas2, stretch=1)
        p2_layout.addWidget(self._toolbar2)
        canvas_splitter.addWidget(panel2)

        canvas_splitter.setStretchFactor(0, 1)
        canvas_splitter.setStretchFactor(1, 1)

        body_layout.addWidget(canvas_splitter, stretch=1)
        root_layout.addLayout(body_layout, stretch=1)

        # ==============================================================
        # STATUS BAR
        # ==============================================================
        self._lbl_status = QLabel(
            "Select a layer, then draw a fault trace on the map")
        self._lbl_status.setStyleSheet("color: gray;")
        root_layout.addWidget(self._lbl_status)

        self.setWidget(root)

    # ------------------------------------------------------------------
    # Signals  (logic unchanged; updated widget references)
    # ------------------------------------------------------------------

    def _connect_signals(self):
        for key, sld in self._sliders.items():
            spn = self._spinboxes[key]
            scale = sld._scale
            sld.valueChanged.connect(
                lambda val, s=spn, sc=scale: (
                    s.blockSignals(True), s.setValue(val / sc), s.blockSignals(False)))
            spn.valueChanged.connect(
                lambda val, sl=sld, sc=scale: (
                    sl.blockSignals(True), sl.setValue(int(val * sc)), sl.blockSignals(False)))
            sld.valueChanged.connect(self._render)

        self._btn_draw.clicked.connect(self._activate_draw_tool)
        self._btn_export.clicked.connect(self._export_png)
        self._btn_refresh.clicked.connect(self._refresh_layer_list)
        self._layer_combo.currentIndexChanged.connect(self._on_layer_selected)

    # ------------------------------------------------------------------
    # Layer selector  (unchanged)
    # ------------------------------------------------------------------

    def _refresh_layer_list(self):
        self._layer_combo.blockSignals(True)
        self._layer_combo.clear()
        self._layer_combo.addItem("— none —", None)
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsRasterLayer):
                self._layer_combo.addItem(layer.name(), layer.id())
        self._layer_combo.blockSignals(False)
        self._on_layer_selected()

    def _on_layer_selected(self):
        lid = self._layer_combo.currentData()
        self._sel_layer = (QgsProject.instance().mapLayer(lid)
                           if lid is not None else None)
        self._render()

    # ------------------------------------------------------------------
    # Map tool  (unchanged)
    # ------------------------------------------------------------------

    def _activate_draw_tool(self):
        canvas = self.iface.mapCanvas()
        if self._map_tool is None:
            self._map_tool = FaultEditTool(canvas, self._on_fault_update)
        self._map_tool.clear()
        canvas.setMapTool(self._map_tool)
        self._lbl_status.setText("Click point 1 on the map …")
        self._lbl_status.setStyleSheet("color: darkorange;")

    def _on_fault_update(self, pt1, pt2):
        self._drawn_mid = QgsPointXY((pt1.x() + pt2.x()) / 2.0,
                                     (pt1.y() + pt2.y()) / 2.0)

        canvas_crs = self.iface.mapCanvas().mapSettings().destinationCrs()
        da = QgsDistanceArea()
        da.setSourceCrs(canvas_crs, QgsProject.instance().transformContext())
        da.setEllipsoid('WGS84')

        dist_km = da.measureLine(pt1, pt2) / 1000.0
        bearing = (math.degrees(da.bearing(pt1, pt2)) + 360) % 360

        for key, val in [("strike", bearing), ("length", min(dist_km, 200.0))]:
            self._spinboxes[key].blockSignals(True)
            self._sliders[key].blockSignals(True)
            self._spinboxes[key].setValue(val)
            self._sliders[key].setValue(int(val * self._sliders[key]._scale))
            self._spinboxes[key].blockSignals(False)
            self._sliders[key].blockSignals(False)

        self._lbl_status.setText(
            f"Fault: {dist_km:.1f} km  |  az {bearing:.0f}°  —  click Draw to reposition")
        self._lbl_status.setStyleSheet("color: darkgreen;")
        self._render()

    # ------------------------------------------------------------------
    # Width helper  (unchanged)
    # ------------------------------------------------------------------

    @staticmethod
    def _fault_width_m(dip_deg):
        return min(15.0 / math.sin(math.radians(max(dip_deg, 1.0))), 80.0) * 1000.0

    # ------------------------------------------------------------------
    # Bbox helper  (unchanged)
    # ------------------------------------------------------------------

    def _get_layer_bbox(self, mid_canvas, grid_half_m):
        canvas_crs = self.iface.mapCanvas().mapSettings().destinationCrs()
        layer_crs = self._sel_layer.crs()
        xform = QgsCoordinateTransform(
            canvas_crs, layer_crs, QgsProject.instance())
        mid_layer = xform.transform(mid_canvas)

        if layer_crs.isGeographic():
            lat_rad = math.radians(mid_layer.y())
            deg_lat = grid_half_m / 111319.9
            cos_lat = max(abs(math.cos(lat_rad)), 0.001)
            deg_lon = grid_half_m / (111319.9 * cos_lat)
            return QgsRectangle(
                mid_layer.x() - deg_lon, mid_layer.y() - deg_lat,
                mid_layer.x() + deg_lon, mid_layer.y() + deg_lat)
        else:
            return QgsRectangle(
                mid_layer.x() - grid_half_m, mid_layer.y() - grid_half_m,
                mid_layer.x() + grid_half_m, mid_layer.y() + grid_half_m)

    # ------------------------------------------------------------------
    # Render  — now drives two separate axes/figures
    # ------------------------------------------------------------------

    def _render(self):
        p = {k: spn.value() for k, spn in self._spinboxes.items()}
        length_m = p["length"] * 1000.0
        depth_m = p["depth"] * 1000.0
        width_m = self._fault_width_m(p["dip"])

        wrapped, ext_km, trace_x, trace_y = _forward_model(
            p["strike"], p["dip"], length_m, width_m, depth_m, p["rake"], p["slip"])

        # Cache for export
        self._last_wrapped = wrapped
        self._last_ext_km = ext_km
        self._last_trace_x = trace_x
        self._last_trace_y = trace_y
        self._last_params = p.copy()
        self._last_width_m = width_m

        # Update info labels
        ftype = _fault_type(p["rake"])
        M0 = 3e10 * length_m * width_m * p["slip"]
        mw = (math.log10(M0) - 9.1) / 1.5
        self._lbl_fault_type.setText(ftype)
        self._lbl_mw.setText(f"Fault Magnitude  Mw {mw:.2f}")
        self._lbl_m0.setText(f"Fault Moment  {M0:.3E} Nm")

        # ── Canvas 1: Interferogram ────────────────────────────────────
        self._ax1.cla()

        if self._sel_layer is not None and self._drawn_mid is not None:
            grid_half_m = ext_km * 1000.0
            bbox = self._get_layer_bbox(self._drawn_mid, grid_half_m)
            phase_arr = _read_raster_phase(self._sel_layer, bbox, 400, 400)
            if phase_arr is not None:
                im1 = self._ax1.imshow(
                    phase_arr, cmap="hsv", origin="upper",
                    extent=[-ext_km, ext_km, -ext_km, ext_km],
                    vmin=-math.pi, vmax=math.pi,
                    aspect="auto", zorder=0)
                if self._cbar1 is None:
                    self._cbar1 = self._fig1.colorbar(
                        im1, ax=self._ax1, fraction=0.046, pad=0.04)
                    self._cbar1.set_label("Phase [rad]", fontsize=7)
                    self._cbar1.ax.tick_params(labelsize=6)
                else:
                    self._cbar1.update_normal(im1)
                self._ax1.set_title(
                    "Interferogram (observed)", fontsize=8, pad=3)
            else:
                self._ax1.text(0.5, 0.5, "No interferogram selected",
                               ha="center", va="center", fontsize=9,
                               color="gray", transform=self._ax1.transAxes)
        else:
            self._ax1.text(0.5, 0.5,
                           "No interferogram selected\n\nSelect a layer and\ndraw a fault trace",
                           ha="center", va="center", fontsize=9,
                           color="gray", transform=self._ax1.transAxes)
            self._ax1.set_title("Interferogram", fontsize=8, pad=3)

        self._ax1.set_xlabel("East offset [km]", fontsize=7)
        self._ax1.set_ylabel("North offset [km]", fontsize=7)
        self._ax1.tick_params(labelsize=6)
        self._canvas1.draw_idle()

        # ── Canvas 2: Forward model ────────────────────────────────────
        self._ax2.cla()

        im2 = self._ax2.imshow(
            wrapped, cmap="hsv", origin="lower",
            extent=[-ext_km, ext_km, -ext_km, ext_km],
            vmin=-math.pi, vmax=math.pi,
            interpolation="bilinear",
            alpha=1.0, zorder=1)

        # Fault trace — black on HSV works universally
        self._ax2.plot(trace_x, trace_y, color="black",
                       linewidth=1.5, zorder=2, solid_capstyle="round")

        self._ax2.set_xlabel("East offset [km]", fontsize=7)
        self._ax2.set_ylabel("North offset [km]", fontsize=7)
        self._ax2.set_title("Forward Model  (Okada 1985)", fontsize=8, pad=3)
        self._ax2.tick_params(labelsize=6)

        if self._cbar2 is None:
            self._cbar2 = self._fig2.colorbar(
                im2, ax=self._ax2, fraction=0.046, pad=0.04)
            self._cbar2.set_label("Phase [rad]", fontsize=7)
            self._cbar2.ax.tick_params(labelsize=6)
        else:
            self._cbar2.update_normal(im2)

        self._canvas2.draw_idle()

    # ------------------------------------------------------------------
    # Export PNG  (unchanged backend logic)
    # ------------------------------------------------------------------

    def _export_png(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save InSAR Comparison", "", "PNG Image (*.png);;All Files (*)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"

        dlg = _DpiDialog(self)
        if dlg.exec_() != QDialog.Accepted:
            return
        dpi = dlg.dpi()

        p = self._last_params
        wrapped = self._last_wrapped
        ext = self._last_ext_km
        trace_x = self._last_trace_x
        trace_y = self._last_trace_y
        width_m = self._last_width_m
        length_m = p["length"] * 1000.0
        M0 = 3e10 * length_m * width_m * p["slip"]
        mw = (math.log10(M0) - 9.1) / 1.5
        ftype = _fault_type(p["rake"])

        fig = Figure(figsize=(16, 9.5))
        fig.subplots_adjust(left=0.05, right=0.95,
                            top=0.91, bottom=0.28, wspace=0.14)

        ax_orig = fig.add_subplot(1, 2, 1)
        ax_model = fig.add_subplot(1, 2, 2)

        # Left: original interferogram
        raster_shown = False
        if self._sel_layer is not None and self._drawn_mid is not None:
            grid_half_m = ext * 1000.0
            bbox = self._get_layer_bbox(self._drawn_mid, grid_half_m)
            phase_arr = _read_raster_phase(self._sel_layer, bbox, 800, 800)
            if phase_arr is not None:
                ax_orig.imshow(phase_arr, cmap="hsv", origin="upper",
                               vmin=-math.pi, vmax=math.pi, aspect="auto")
                ax_orig.set_title("Interferogram  (same region as model)",
                                  fontsize=10, fontweight="bold")
                ax_orig.axis("off")
                raster_shown = True

        if not raster_shown:
            ax_orig.text(0.5, 0.5, "No interferogram\nselected",
                         ha="center", va="center", fontsize=12,
                         transform=ax_orig.transAxes, color="gray")
            ax_orig.set_facecolor("#1a1a1a")
            ax_orig.set_title("Interferogram", fontsize=10, fontweight="bold")
            ax_orig.axis("off")

        # Right: forward model
        if wrapped is not None:
            im = ax_model.imshow(
                wrapped, cmap="hsv", origin="lower",
                extent=[-ext, ext, -ext, ext],
                vmin=-math.pi, vmax=math.pi,
                interpolation="bilinear")
            ax_model.plot(trace_x, trace_y, "w-", linewidth=2)
            fig.colorbar(im, ax=ax_model, fraction=0.04, pad=0.02,
                         label="Phase [rad]")
        ax_model.set_xlabel("East offset [km]", fontsize=9)
        ax_model.set_ylabel("North offset [km]", fontsize=9)
        ax_model.set_title("Forward Model  (Okada 1985)",
                           fontsize=10, fontweight="bold")
        ax_model.tick_params(labelsize=8)

        fig.suptitle(f"{ftype}  |  Mw {mw:.2f}",
                     fontsize=13, fontweight="bold")

        line1 = (f"Strike: {p['strike']:.0f}°     Dip: {p['dip']:.0f}°     "
                 f"Rake: {p['rake']:.0f}°     Length: {p['length']:.1f} km     "
                 f"Slip: {p['slip']:.2f} m")
        line2 = (f"Depth (top): {p['depth']:.1f} km     "
                 f"Width (derived): {width_m / 1000.0:.1f} km     "
                 f"M\u2080: {M0:.3E} Nm     "
                 f"LOS incidence: {_INCIDENCE_DEG}°     "
                 f"\u03bb: {_WAVELENGTH_M * 100.0:.1f} cm  (C-band, Sentinel-1 descending)")

        fig.text(0.5, 0.21, line1, ha="center", va="center", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.5",
                           facecolor="#eef2f7", edgecolor="#99aacc", linewidth=1.2))
        fig.text(0.5, 0.12, line2, ha="center", va="center", fontsize=10,
                 bbox=dict(boxstyle="round,pad=0.5",
                           facecolor="#eef2f7", edgecolor="#99aacc", linewidth=1.2))

        canvas_agg = FigureCanvasAgg(fig)
        canvas_agg.print_figure(path, dpi=dpi)

        self._lbl_status.setText(
            f"Saved → {os.path.basename(path)}  ({dpi} dpi)")
        self._lbl_status.setStyleSheet("color: darkgreen;")
