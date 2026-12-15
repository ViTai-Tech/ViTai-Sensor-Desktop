import sys

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QDialog, QGraphicsScene, QGraphicsView, QPushButton, QGroupBox,
)
from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QImage, QPixmap, QFont, QBrush, QColor, QPainter, QPen
import cv2
import numpy as np
from app.sdk import VTSDataType
from app import camera_params


_MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"

# 以只读复选框展示的开关类参数
_SWITCH_KEYS = ("auto_exposure", "auto_white_balance")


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


class _ZoomGraphicsView(QGraphicsView):
    zoomChanged = pyqtSignal(float)
    fitRequested = pyqtSignal()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return

        factor = 1.15 ** (delta / 120.0)
        new_scale = self.transform().m11() * factor
        if not 0.05 <= new_scale <= 50.0:
            event.ignore()
            return

        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.scale(factor, factor)
        self.zoomChanged.emit(new_scale)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.fitRequested.emit()
        event.accept()


class _CheckIndicator(QWidget):
    """只读复选框指示框：边框与面板输入框一致，勾选时画对勾。

    不复用 QCheckBox 的原生指示器，避免系统主题叠加出多余的圆形底框。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._checked = False
        self.setFixedSize(16, 16)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_checked(self, checked):
        checked = bool(checked)
        if checked != self._checked:
            self._checked = checked
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(0, 0, -1, -1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#22d3ee" if self._checked else "#0f172a"))
        painter.drawRoundedRect(rect, 3, 3)
        painter.setPen(QPen(QColor("#243656"), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 3, 3)
        if self._checked:
            x0, y0 = rect.left() + 3, rect.top() + 7
            x1, y1 = rect.left() + 6, rect.top() + 10
            x2, y2 = rect.left() + 11, rect.top() + 4
            painter.setPen(QPen(QColor("#0a0f1a"), 1.8,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(x0, y0, x1, y1)
            painter.drawLine(x1, y1, x2, y2)


class CameraParamsPanel(QWidget):
    """放大窗口右侧数据面板：展示连接时按 SN 保存的相机参数。

    「自动曝光」一行用复选框展示保存的自动曝光状态（勾选=开启），
    其余行（含白平衡、曝光）显示数值。
    """

    def __init__(self, sn="", parent=None):
        super().__init__(parent)
        self._sn = sn or ""
        self.setMinimumWidth(196)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        box = QGroupBox("相机参数")
        box.setStyleSheet(
            "QGroupBox { color: #cbd5e1; font-size: 12px; font-weight: bold; "
            "border: 1px solid #1a3a5c; border-radius: 6px; margin-top: 6px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 3px; }"
        )
        grid = QGridLayout(box)
        grid.setContentsMargins(10, 12, 10, 10)
        grid.setSpacing(5)

        sn_title = QLabel("SN")
        sn_title.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.sn_value = QLabel(self._sn or "--")
        self.sn_value.setFont(QFont(_MONO_FONT, 9))
        self.sn_value.setStyleSheet("color: #67e8f9;")
        self.sn_value.setWordWrap(True)
        grid.addWidget(sn_title, 0, 0)
        grid.addWidget(self.sn_value, 0, 1)

        self._value_labels = {}
        for row, (key, label) in enumerate(camera_params.PROC_ROWS, 1):
            name = QLabel(label)
            name.setStyleSheet("color: #94a3b8; font-size: 11px;")
            if key in _SWITCH_KEYS:
                value = _CheckIndicator()
                grid.addWidget(value, row, 1,
                               Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            else:
                value = QLabel("--")
                value.setFont(QFont(_MONO_FONT, 10))
                value.setStyleSheet("color: #e2e8f0;")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(value, row, 1)
            grid.addWidget(name, row, 0)
            self._value_labels[key] = value

        hint = QLabel("自动曝光/自动白平衡 勾选表示连接时已开启对应自动模式")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 10px;")
        outer.addWidget(box, 1)
        outer.addWidget(hint)
        self.refresh()

    def set_sn(self, sn):
        self._sn = sn or ""
        self.sn_value.setText(self._sn or "--")
        self.refresh()

    def refresh(self):
        """从共享存储按 SN 重新读取参数。"""
        params = camera_params.get(self._sn)
        for key, widget in self._value_labels.items():
            if key in _SWITCH_KEYS:
                widget.set_checked(
                    camera_params.state_text(self._sn, key) == "开启"
                )
            else:
                value = params.get(key, "--")
                widget.setText(str(value) if value is not None else "--")
                widget.setStyleSheet("color: #e2e8f0;")


class ImageZoomDialog(QDialog):
    """点击图像后弹出的放大查看窗口，点击 .. 按钮才展开右侧相机参数面板。

    放大倍数大于 1 时关闭平滑插值，直接显示原始像素，避免放大后变糊。
    """

    def __init__(self, pixmap: QPixmap, sn="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("图像放大")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setModal(False)
        self._pixmap = pixmap
        self._initialized = False
        self._sn = sn or ""
        self.params_panel = None
        self._panel_extra = 0
        self._panel_expanded = False

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            width = min(avail.width() - 40, max(640, pixmap.width() + 80))
            height = min(avail.height() - 80, max(480, pixmap.height() + 120))
            self.resize(max(400, width), max(300, height))
            self.move(avail.center() - self.rect().center())
        else:
            self.resize(900, 700)

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        left = QVBoxLayout()
        left.setSpacing(6)

        top = QHBoxLayout()
        self.info_label = QLabel(f"{pixmap.width()} × {pixmap.height()} px")
        self.info_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.zoom_label.setStyleSheet("color: #67e8f9; font-size: 11px;")
        fit_btn = QPushButton("适应窗口")
        fit_btn.clicked.connect(self._fit_view)
        orig_btn = QPushButton("1:1")
        orig_btn.setToolTip("按原始像素显示，不做插值")
        orig_btn.clicked.connect(self._reset_zoom)
        self.expand_btn = QPushButton("•••")
        self.expand_btn.setFixedWidth(44)
        self.expand_btn.setToolTip("展开相机参数")
        # 实心圆点在同色下比中文笔画更显白，故压暗到偏灰蓝并回到常规字重，
        # 使其与其它按钮文字的观感一致。
        self.expand_btn.setStyleSheet(
            "QPushButton { color: #b6c2d4; padding: 6px 6px; "
            "font-size: 14px; font-weight: 600; }"
            "QPushButton:hover { color: #e2e8f0; }"
        )
        self.expand_btn.clicked.connect(self._toggle_params_panel)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        top.addWidget(self.info_label)
        top.addStretch(1)
        top.addWidget(self.zoom_label)
        top.addWidget(fit_btn)
        top.addWidget(orig_btn)
        top.addWidget(self.expand_btn)
        top.addWidget(close_btn)
        left.addLayout(top)

        self._scene = QGraphicsScene(self)
        self._scene.setBackgroundBrush(QBrush(QColor("#070b14")))
        self._item = self._scene.addPixmap(pixmap)

        self._view = _ZoomGraphicsView(self._scene, self)
        self._view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        self._view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.setStyleSheet(
            "border: 1px solid #1a3a5c; border-radius: 6px; background-color: #070b14;"
        )
        self._view.zoomChanged.connect(self._set_zoom_label)
        self._view.fitRequested.connect(self._fit_view)
        left.addWidget(self._view, 1)

        hint = QLabel("滚轮缩放 · 拖动平移 · 双击适应窗口 · 实时同步 · Esc 关闭")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        left.addWidget(hint)

        root.addLayout(left, 1)

    def set_sensor_sn(self, sn):
        """同步传感器 SN；面板未展开时只记录，展开时再用于渲染。"""
        self._sn = sn or ""
        if self.params_panel is not None:
            self.params_panel.set_sn(self._sn)

    def _toggle_params_panel(self):
        """展开/收起相机参数面板。

        面板只在首次点击时创建一次，之后仅切换显隐，避免反复销毁/重建控件
        造成的时序问题；展开时整体加宽弹窗，左侧图像宽度保持不变。
        """
        if self.params_panel is None:
            panel = CameraParamsPanel(self._sn, self)
            panel.hide()
            self.layout().addWidget(panel)
            self.params_panel = panel

        panel = self.params_panel
        if not self._panel_expanded:
            left_width = self._view.width()
            panel.set_sn(self._sn)
            panel.show()
            self.layout().activate()
            # 面板占用了多少宽度，就把窗口加宽多少，让左侧恢复原宽。
            extra = left_width - self._view.width()
            if extra <= 0:
                extra = panel.width() + self.layout().spacing()
            self._panel_extra = extra
            self.resize(self.width() + extra, self.height())
            self._keep_on_screen()
            self._panel_expanded = True
            self.expand_btn.setToolTip("收起相机参数")
        else:
            panel.hide()
            extra = self._panel_extra or (
                panel.sizeHint().width() + self.layout().spacing()
            )
            self.resize(max(400, self.width() - extra), self.height())
            self._panel_expanded = False
            self.expand_btn.setToolTip("展开相机参数")

    def _keep_on_screen(self):
        """加宽后若右边界超出屏幕，则整体左移，保证面板仍可见。"""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        if self.x() + self.width() > avail.right() + 1:
            self.move(max(avail.left(), avail.right() + 1 - self.width()), self.y())

    def set_pixmap(self, pixmap):
        """原图刷新时同步弹窗内容，保留当前缩放和平移位置。"""
        if not isinstance(pixmap, QPixmap) or pixmap.isNull():
            self._pixmap = QPixmap()
            self._item.setPixmap(self._pixmap)
            self.info_label.setText("无信号")
            return
        self._pixmap = pixmap
        self._item.setPixmap(pixmap)
        self.info_label.setText(f"{pixmap.width()} × {pixmap.height()} px")

    def showEvent(self, event):
        super().showEvent(event)
        if not self._initialized:
            self._initialized = True
            self.fit_on_open()

    def fit_on_open(self):
        """打开窗口时适应窗口；下一事件循环再校正一次窗口布局后的尺寸。"""
        self._fit_view()
        QTimer.singleShot(0, self._fit_view)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.accept()
        else:
            super().keyPressEvent(event)

    def _fit_view(self):
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)
        self._set_zoom_label(self._view.transform().m11())

    def _reset_zoom(self):
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.resetTransform()
        self._view.centerOn(self._item)
        self._set_zoom_label(1.0)

    def _set_zoom_label(self, scale: float):
        self.zoom_label.setText(f"{scale * 100:.0f}%")
        # 放大时不插值，保留原始像素；缩小时平滑，避免摩尔纹和锯齿。
        self._view.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform, scale <= 1.0 + 1e-6
        )
        self._view.viewport().update()


class ImageLabel(QLabel):
    clicked = pyqtSignal()
    pixmapChanged = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(100, 70)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pixmap = None
        self._source_array = None
        self._loading = False
        self._orient_fix = False
        self._zoom_dialog = None
        self._sensor_sn = ""
        self.setStyleSheet(_IMG_IDLE_STYLE)
        self.setFont(QFont(_MONO_FONT, 10))
        self.setText("无信号")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("点击放大查看")

    def set_sensor_sn(self, sn: str) -> None:
        """设置该图像对应的传感器 SN，放大窗口据此取保存的相机参数。"""
        self._sensor_sn = sn or ""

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
        self.pixmapChanged.emit(self._pixmap)

    def set_no_signal(self):
        """清除画面并显示“无信号”占位（传感器断流 / 拔线）。"""
        self._pixmap = None
        self._source_array = None
        self._loading = False
        self.setStyleSheet(_IMG_IDLE_STYLE)
        self._update_display()
        self.pixmapChanged.emit(None)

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
        self.pixmapChanged.emit(self._pixmap)

   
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

    def _open_zoom_dialog(self):
        is_new = self._zoom_dialog is None
        was_visible = self._zoom_dialog is not None and self._zoom_dialog.isVisible()
        if is_new:
            dialog = ImageZoomDialog(self._pixmap, self._sensor_sn, parent=self)
            self._zoom_dialog = dialog
            self.pixmapChanged.connect(dialog.set_pixmap)
            dialog.destroyed.connect(self._on_zoom_dialog_destroyed)
        else:
            self._zoom_dialog.set_pixmap(self._pixmap)
            self._zoom_dialog.set_sensor_sn(self._sensor_sn)
        self._zoom_dialog.show()
        if not is_new and not was_visible:
            self._zoom_dialog.fit_on_open()
        self._zoom_dialog.raise_()
        self._zoom_dialog.activateWindow()

    def _on_zoom_dialog_destroyed(self):
        self._zoom_dialog = None

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self._loading
            and self._pixmap is not None
            and not self._pixmap.isNull()
        ):
            self.clicked.emit()
            self._open_zoom_dialog()
            return
        super().mousePressEvent(event)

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
