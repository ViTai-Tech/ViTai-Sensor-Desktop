import sys

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGroupBox
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QGuiApplication, QFont
import pyqtgraph as pg
import numpy as np
from collections import deque
from app.sdk import VTSDataType


_MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"

# 曲线配色：霓虹感但不过度刺眼（表头复选框与数值共用同一套颜色）
FX_COLOR = "#f87171"
FY_COLOR = "#34d399"
FZ_COLOR = "#38bdf8"
FORCE_COLORS = {"fx": FX_COLOR, "fy": FY_COLOR, "fz": FZ_COLOR}
_REF_COLOR = "#334155"
_PLOT_BG = "#070b14"
_AXIS_COLOR = "#475569"
_TICK_COLOR = "#334155"
_LABEL_MUTED = "#64748b"


class ForcePlots(QWidget):
    """三轴力共用一张折线图，数值在右侧按 Fx / Fy / Fz 竖向排列。"""

    _KEYS = ("fx", "fy", "fz")

    def __init__(self, parent=None):
        super().__init__(parent)
        self._buffer = deque(maxlen=300)  # 可见帧：30Hz 下约 10 秒波形历史
        self._visible = {key: True for key in self._KEYS}
        self._setup_ui()

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        pg.setConfigOptions(antialias=True)

        self.plot = self._new_plot()
        self.axis = self.plot.getPlotItem().getAxis("left")
        self.refs = self._new_ref_lines(self.plot)
        self.curves = {
            key: self.plot.plot(pen=pg.mkPen(FORCE_COLORS[key], width=2))
            for key in self._KEYS
        }
        # 兼容旧代码中的曲线属性名
        self.fx_curve, self.fy_curve, self.fz_curve = (self.curves[k] for k in self._KEYS)

        self.fx_value = self._new_value_label(FX_COLOR)
        self.fy_value = self._new_value_label(FY_COLOR)
        self.fz_value = self._new_value_label(FZ_COLOR)

        # 数值保持原来的竖向位置：分别占据上/中/下三段，右对齐
        value_col = QWidget()
        value_l = QVBoxLayout(value_col)
        value_l.setContentsMargins(0, 0, 0, 0)
        value_l.setSpacing(2)
        for lab in (self.fx_value, self.fy_value, self.fz_value):
            row = QWidget()
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 0, 0, 0)
            rl.addStretch(1)
            rl.addWidget(lab)
            value_l.addWidget(row, 1)

        layout.addWidget(self.plot, 1)
        layout.addWidget(value_col)

    def _new_plot(self):
        p = pg.PlotWidget()
        p.setBackground(_PLOT_BG)
        p.showGrid(x=False, y=False)   # 关闭默认网格，参考线改由 _new_ref_lines 显式绘制
        pi = p.getPlotItem()
        pi.hideButtons()
        pi.showAxis("left")
        pi.hideAxis("bottom")
        pi.setMouseEnabled(x=False, y=False)

        # 纵坐标（y 轴）：小字号、紧凑宽度；轴线与刻度文字灰色，刻度短线浅灰
        y_axis = pi.getAxis("left")
        y_axis.setStyle(tickFont=QFont(_MONO_FONT, 7))
        y_axis.setWidth(38)
        y_axis.setPen(pg.mkPen(_AXIS_COLOR))
        y_axis.setTextPen(pg.mkPen(_AXIS_COLOR))
        y_axis.setTickPen(pg.mkPen(_TICK_COLOR))
        return p

    def _new_ref_lines(self, plot):
        """共享纵轴的三条参考线（-峰值 / 0 / +峰值），位置随峰值更新。"""
        refs = []
        for _ in range(3):
            ln = pg.InfiniteLine(
                angle=0,
                pen=pg.mkPen(_REF_COLOR, width=1, style=Qt.PenStyle.DotLine),
            )
            plot.addItem(ln)
            refs.append(ln)
        return refs

    def _new_value_label(self, color):
        lab = QLabel("--")
        lab.setFixedWidth(70)
        lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lab.setFont(QFont(_MONO_FONT, 13, QFont.Weight.Bold))
        lab.setStyleSheet(f"color: {color};")
        return lab

    def set_visible_axes(self, keys):
        """只渲染选中的力曲线；数值标签始终竖向显示且颜色不变。"""
        selected = {str(k).lower() for k in keys}
        for key in self._KEYS:
            visible = key in selected
            self._visible[key] = visible
            self.curves[key].setVisible(visible)
        self._refresh_y_scale()

    def update_data(self, force6d):
        if force6d is None:
            return
        self._buffer.append(force6d)
        if len(self._buffer) == 0:
            return

        x = list(range(len(self._buffer)))
        arr = np.array(self._buffer)
        for i, key in enumerate(self._KEYS):
            self.curves[key].setData(x, arr[:, i])

        # 右侧固定数值
        self.fx_value.setText(f"{arr[-1, 0]:.3f}")
        self.fy_value.setText(f"{arr[-1, 1]:.3f}")
        self.fz_value.setText(f"{arr[-1, 2]:.3f}")
        self.fx_value.setText(f"{arr[-1, 0]:.3f}")
        self.fy_value.setText(f"{arr[-1, 1]:.3f}")
        self.fz_value.setText(f"{arr[-1, 2]:.3f}")

        # 共享纵轴：以选中曲线的可见帧最大绝对值为上下界，0 居中不变
        self._refresh_y_scale()

    def _refresh_y_scale(self):
        if not self._buffer:
            return
        abs_arr = np.abs(np.array(self._buffer))
        cols = [i for i, key in enumerate(self._KEYS) if self._visible[key]]
        v = float(abs_arr[:, cols].max()) if cols else 0.01
        self._apply_y_scale(v)

    def _apply_y_scale(self, v):
        v = max(v, 0.01)   # 防止零范围
        margin = v * 0.2   # 上下留白，避免刻度标签贴边被裁
        self.plot.setYRange(-v - margin, v + margin, padding=0)
        ticks = [
            (-v, self._fmt(-v)),
            (0.0, "0"),
            (v, self._fmt(v)),
        ]
        self.axis.setTicks([ticks, []])
        # 数值参考线对齐到当前刻度值
        self.refs[0].setPos(-v)
        self.refs[1].setPos(0.0)
        self.refs[2].setPos(v)

    def _fmt(self, v):
        av = abs(v)
        if av >= 100:
            return f"{v:.0f}"
        if av >= 10:
            return f"{v:.1f}"
        return f"{v:.2f}"

    def reset(self):
        self._buffer.clear()
        for curve in self.curves.values():
            curve.setData([], [])
        for lab in (self.fx_value, self.fy_value, self.fz_value):
            lab.setText("--")
        self.axis.setTicks([[], []])
        for ln in self.refs:
            ln.setPos(0.0)


class DataPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        title = QLabel("力")
        title.setObjectName("TileCaption")
        title.setStyleSheet(
            "color: #22d3ee; font-size: 11px; font-weight: 700; letter-spacing: 1px;"
        )
        layout.addWidget(title)
        self.force_plots = ForcePlots()
        layout.addWidget(self.force_plots)

        slip_group = QGroupBox("滑动检测")
        sg_layout = QHBoxLayout(slip_group)
        self.slip_indicator = QLabel("●")
        self.slip_indicator.setFont(QFont("", 12))
        self.slip_indicator.setStyleSheet("color: #34d399")
        self.slip_label = QLabel("--")
        self.slip_label.setFont(QFont(_MONO_FONT, 11, QFont.Weight.Bold))
        sg_layout.addWidget(self.slip_indicator)
        sg_layout.addWidget(self.slip_label)
        sg_layout.addStretch()
        layout.addWidget(slip_group)

        layout.addStretch()

    def update_data(self, data: dict):
    
        if VTSDataType.FORCE6D_VECTOR in data:
            f = data[VTSDataType.FORCE6D_VECTOR]
     
            if f is not None and len(f) >= 6:
                self.force_plots.update_data(f)

        if VTSDataType.SLIP_STATE in data:
            state = data[VTSDataType.SLIP_STATE]
          
            if state is not None:
                state_name = str(state.name)
                self.slip_label.setText(state_name)
                if "SLIP" in state_name.upper():
                    self.slip_indicator.setStyleSheet("color: #f87171")
                    self.slip_label.setStyleSheet("color: #f87171")
                elif "UNSTABLE" in state_name.upper():
                    self.slip_indicator.setStyleSheet("color: #fbbf24")
                    self.slip_label.setStyleSheet("color: #fbbf24")
                else:
                    self.slip_indicator.setStyleSheet("color: #34d399")
                    self.slip_label.setStyleSheet("color: #e2e8f0")

    def reset(self):
        self.slip_label.setText("--")
        self.slip_indicator.setStyleSheet("color: #34d399")
        self.slip_label.setStyleSheet("")
        self.force_plots.reset()
