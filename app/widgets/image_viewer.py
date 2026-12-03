import sys

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QGuiApplication, QImage, QPixmap, QFont
import cv2
import numpy as np
from app.sdk import VTSDataType


_MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"


def _fix_orientation(arr: np.ndarray) -> np.ndarray:
    """515 传感器输出朝向修正。

    正确图顺时针角点为 A(左上) B(右上) C(右下) D(左下)，实际输出为 C B A D，
    即沿「副对角线(右上↔左下)」的镜像，等价于先转置再旋转 180°。

    若实测只需要普通的 180° 旋转（不交换宽高），把下面一行换成：
        return cv2.rotate(arr, cv2.ROTATE_180)
    """
    return cv2.rotate(cv2.transpose(arr), cv2.ROTATE_180)

_IMG_IDLE_STYLE = (
    "background-color: #070b14;"
    "border: 1px solid #1a3a5c;"
    "border-radius: 8px;"
    "color: #475569;"
)
_IMG_LOADING_STYLE = (
    "background-color: #070b14;"
    "border: 1px solid #1a3a5c;"
    "border-radius: 8px;"
    "color: #67e8f9;"
)


class ImageLabel(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(100, 70)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pixmap = None
        self._source_array = None
        self._loading = False
        self._orient_fix = False
        self.setStyleSheet(_IMG_IDLE_STYLE)
        self.setFont(QFont(_MONO_FONT, 10))
        self.setText("无信号")

    def set_orientation_fix(self, enabled: bool) -> None:
        """是否启用 GF515 系列传感器的输出朝向修正（ABCD -> CBAD 的镜像还原）。

        由上层根据传感器 SN 是否以 ``GF515`` 开头来调用。
        """
        self._orient_fix = bool(enabled)

    def sizeHint(self):
        # 固定返回稳定尺寸，避免 setPixmap 改变 sizeHint 导致首帧到达时行高突变。
        # 这里不用 QSizePolicy.Ignored：在 Windows 上 Ignored 会让 pixmap
        # 无法按实际尺寸渲染，表现为只有第一行显示图像、其余行图片空白。
        return QSize(160, 120)

    def minimumSizeHint(self):
        return QSize(100, 70)

    def set_loading(self, loading):
        if self._loading == loading:
            return
        self._loading = loading
        if loading:
            self._pixmap = None
            self.setStyleSheet(_IMG_LOADING_STYLE)
        else:
            self.setStyleSheet(_IMG_IDLE_STYLE)
        self._update_display()

    def set_no_signal(self):
        """清除画面并显示“无信号”占位（传感器断流 / 拔线）。"""
        self._pixmap = None
        self._source_array = None
        self._loading = False
        self.setStyleSheet(_IMG_IDLE_STYLE)
        self._update_display()

    def set_image(self, img_array, is_depth=False):
        if img_array is None:
            return

        # GF515 系列传感器输出朝向修正（ABCD -> CBAD 的镜像还原），
        # 是否启用由 set_orientation_fix 根据 SN 决定是否开启。
        if self._orient_fix:
            img_array = _fix_orientation(img_array)

        was_loading = self._loading
        self._loading = False
        # 每帧重复设置相同 stylesheet 会触发无谓重绘，只在退出加载态时更新。
        if was_loading:
            self.setStyleSheet(_IMG_IDLE_STYLE)

        if len(img_array.shape) == 2:
            img = img_array.copy()
            valid = ~np.isnan(img) & ~np.isinf(img)
            if valid.any():
                if is_depth:
                    vmin, vmax = 0.0, 1.5
                else:
                    vmin, vmax = np.percentile(img[valid], [2, 98])
                img = np.clip(img, vmin, vmax)
                img = (img - vmin) / (vmax - vmin + 1e-8) * 255
            else:
                img = np.zeros_like(img)
            img = img.astype(np.uint8)
            img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        self._pixmap = QPixmap.fromImage(qt_img)
        self._source_array = rgb
        self._update_display()

   
    def _update_display(self):
        if self._loading:
            self.setPixmap(QPixmap())
            self.setText("加载中...")
            return
        if self._pixmap and not self._pixmap.isNull():
            s = self.size()
            if s.width() > 1 and s.height() > 1:
                scaled = self._pixmap.scaled(
                    s,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.setPixmap(scaled)
                return
        self.setPixmap(QPixmap())
        self.setText("无信号")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()


class ForceValueWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(18)

        val_font = QFont(_MONO_FONT, 28, QFont.Weight.Bold)
        lbl_font = QFont(QGuiApplication.font().family(), 14, QFont.Weight.Bold)

        fx_row = QHBoxLayout()
        fx_row.setSpacing(8)
        self.fx_val = QLabel("0.000")
        self.fx_val.setFont(val_font)
        self.fx_val.setStyleSheet("color: #f87171")
        fx_row.addStretch()
        fx_row.addWidget(QLabel("Fx", font=lbl_font))
        fx_row.addWidget(self.fx_val)
        fx_row.addWidget(QLabel("N"))
        fx_row.addStretch()
        layout.addLayout(fx_row)
        layout.addStretch(1)

        fy_row = QHBoxLayout()
        fy_row.setSpacing(8)
        self.fy_val = QLabel("0.000")
        self.fy_val.setFont(val_font)
        self.fy_val.setStyleSheet("color: #34d399")
        fy_row.addStretch()
        fy_row.addWidget(QLabel("Fy", font=lbl_font))
        fy_row.addWidget(self.fy_val)
        fy_row.addWidget(QLabel("N"))
        fy_row.addStretch()
        layout.addLayout(fy_row)
        layout.addStretch(1)

        fz_row = QHBoxLayout()
        fz_row.setSpacing(8)
        self.fz_val = QLabel("0.000")
        self.fz_val.setFont(val_font)
        self.fz_val.setStyleSheet("color: #38bdf8")
        fz_row.addStretch()
        fz_row.addWidget(QLabel("Fz", font=lbl_font))
        fz_row.addWidget(self.fz_val)
        fz_row.addWidget(QLabel("N"))
        fz_row.addStretch()
        layout.addLayout(fz_row)
        layout.addStretch(1)

    def update_values(self, f):
        if f is not None and len(f) >= 3:
            self.fx_val.setText(f"{f[0]:.3f}")
            self.fy_val.setText(f"{f[1]:.3f}")
            self.fz_val.setText(f"{f[2]:.3f}")


class ImageViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._current_data = {}

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        grid = QGridLayout()
        grid.setSpacing(2)

        self.warped_view = ImageLabel()
        self.depth_view = ImageLabel()
        self.marker_view = ImageLabel()
        self.force_values = ForceValueWidget()

        for text, r, c in (("原始图", 0, 0), ("深度图", 2, 0), ("标记点", 2, 1)):
            cap = QLabel(text)
            cap.setObjectName("TileCaption")
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(cap, r, c, Qt.AlignmentFlag.AlignCenter)

        grid.addWidget(QLabel(""), 0, 1)
        grid.addWidget(self.warped_view, 1, 0)
        grid.addWidget(self.force_values, 1, 1)
        grid.addWidget(self.depth_view, 3, 0)
        grid.addWidget(self.marker_view, 3, 1)

        grid.setRowStretch(0, 0)
        grid.setRowStretch(1, 1)
        grid.setRowStretch(2, 0)
        grid.setRowStretch(3, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        layout.addLayout(grid)

    # def set_loading(self, loading):
    #     self.warped_view.set_loading(loading)
    #     self.depth_view.set_loading(loading)
    #     self.marker_view.set_loading(loading)

    def update_data(self, data: dict):
        if VTSDataType.WARPED_IMG in data:
            self.warped_view.set_image(data[VTSDataType.WARPED_IMG])
        if VTSDataType.DEPTH_MAP in data:
            self.depth_view.set_image(data[VTSDataType.DEPTH_MAP], is_depth=True)
        if VTSDataType.MARKER_IMG in data:
            self.marker_view.set_image(data[VTSDataType.MARKER_IMG])
        if VTSDataType.FORCE6D_VECTOR in data:
            self.force_values.update_values(data[VTSDataType.FORCE6D_VECTOR])
