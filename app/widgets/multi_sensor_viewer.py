import os
import threading

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QLabel,
    QFrame,
    QStackedWidget,
    QScrollBar,
    QCheckBox,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QGuiApplication, QFont

from app.widgets.image_viewer import ImageLabel
# 3D 暂注释掉，默认只渲染 2D（代码先留着）
# from app.widgets.depth_3d_view import Depth3DWidget
from app.widgets.depth_3d_view import DepthViewWidget
# 点云 3D 暂注释掉，改用 MARKER_IMG 图片渲染（代码先留着）
# from app.widgets.point_cloud_view import PointCloudWidget
from app.widgets.data_panel import ForcePlots, FORCE_COLORS
from app.sdk import VTSDataType
# 仅 3D 点云位移计算用到，已随 3D 一起注释掉
# import numpy as np


class _WarpedMaskThread(QThread):
    """WTUVL 遮层计算线程：只在连接后 / 校准后第一帧各算一次。

    算出的 mask 与检测框会缓存复用，后续帧只在 GUI 线程做一次廉价的像素叠加与画框。
    """

    mask_ready = pyqtSignal(int, object, object)

    def __init__(self, onnx_path=None):
        super().__init__()
        self._onnx_path = onnx_path
        self._running = True
        self._lock = threading.Lock()
        self._pending = None   # (seq, img)
        self._seq = 0

    def request_mask(self, img):
        if img is None:
            return
        try:
            frame = img.copy()
        except Exception:
            return
        with self._lock:
            if not self._running:
                return
            self._seq += 1
            # 只保留最新请求，避免校准期间排队多次推理。
            self._pending = (self._seq, frame)

    def clear(self):
        with self._lock:
            self._pending = None

    def snapshot_seq(self):
        with self._lock:
            return self._seq

    def stop(self):
        self._running = False
        self.clear()
        self.requestInterruption()

    def run(self):
        while self._running and not self.isInterruptionRequested():
            with self._lock:
                item = self._pending
                self._pending = None
            if item is None:
                self.msleep(10)
                continue

            seq, img = item
            try:
                from app.warped_img_mask import generate_warped_mask_and_boxes, get_processor

                mask, boxes = generate_warped_mask_and_boxes(img, onnx_path=self._onnx_path)
                processor = get_processor(onnx_path=self._onnx_path)
                seg_name = os.path.basename(processor.onnx_path) if processor else "-"
                det_name = (
                    os.path.basename(processor.det_onnx_path)
                    if processor is not None and processor.det_onnx_path
                    else "无"
                )
                print(
                    f"[warped mask] {seg_name} | 检测模型 {det_name} | "
                    f"遮层{'有' if mask is not None else '空'} | "
                    f"检测框 {0 if boxes is None else len(boxes)} 个"
                )
            except Exception as exc:
                print(f"[warped mask] 遮层计算失败，保留原图: {exc}")
                mask, boxes = None, None
            self.mask_ready.emit(seq, mask, boxes)


class SensorRowWidget(QFrame):
    """单个传感器的显示行：名称 + 原图(力叠加在左上角) + 深度图 + 标记点 + 折线图，全部在同一行。"""

    def __init__(self, sn, parent=None):
        super().__init__(parent)
        self.sn = sn
        self.setObjectName("SensorRow")
        self._setup_ui()

        self._mask_thread = None
        self._mask_epoch = 0
        self._mask_requested = False
        self._mask_unavailable = False
        self._cached_mask = None
        self._cached_boxes = None
        self._latest_img = None
        if self.sn.upper().startswith("WTUVL"):
            self._mask_thread = _WarpedMaskThread(self._warped_mask_model_path())
            self._mask_thread.mask_ready.connect(self._on_mask_ready)
            self._mask_thread.finished.connect(self._mask_thread.deleteLater)
            self._mask_thread.start()

    def _setup_ui(self):
        # 整体行：名称列 tag 下方放帧率与滑动状态，其余为名称 + 图像 + 波形
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(4)

        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)

        # 传感器名称（行首）：SN + 型号标识 tag（仅 GF515/GF220/GF225 渲染型号 tag）
        sn_upper = self.sn.upper()
        if sn_upper.startswith("GF515"):
            model_tag = "GF515"
            tag_color = "#60a5fa"  # 蓝
        elif sn_upper.startswith("GF220"):
            model_tag = "GF220"
            tag_color = "#34d399"  # 绿
        elif sn_upper.startswith("GF225"):
            model_tag = "GF225"
            tag_color = "#f59e0b"  # 橙
        else:
            model_tag = None
        show_model_tag = model_tag is not None
        name_col = QWidget()
        name_l = QVBoxLayout(name_col)
        name_l.setContentsMargins(0, 0, 0, 0)
        name_l.setSpacing(4)
        label_width = 130

        # 上下各放一个可伸缩间隔，把这组标签作为整体在当前行空间内垂直居中，
        # 避免多余行高被平均分配到每个 QLabel 上而把标签拉开。
        name_l.addStretch(1)

        name = QLabel(self.sn)
        name.setObjectName("SensorNameLabel")
        name.setFixedWidth(label_width)
        name.setWordWrap(True)
        name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_l.addWidget(name)
        if show_model_tag:
            name_l.addSpacing(5)
            tag = QLabel(model_tag)
            tag.setFixedWidth(label_width)
            tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tag.setFont(QFont("", 10, QFont.Weight.Bold))
            tag.setStyleSheet(
                f"color: #ffffff; background-color: {tag_color}; "
                "border-radius: 6px; padding: 2px 0;"
            )
            name_l.addWidget(tag)
        name_l.addSpacing(10)
        # 帧率：放在 tag 下方，与每个传感器一一对应
        self.fps_label = QLabel("帧率: --")
        self.fps_label.setFixedWidth(label_width)
        self.fps_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fps_label.setFont(QFont("", 9))
        self.fps_label.setStyleSheet("color: #94a3b8;")
        name_l.addWidget(self.fps_label)
        name_l.addSpacing(10)

        # 滑动状态：放在 tag 下方（帧率之下）
        self.slip_label = QLabel("●\n--")
        self.slip_label.setFixedWidth(label_width)
        self.slip_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.slip_label.setFont(QFont("", 8, QFont.Weight.Bold))
        self.slip_label.setStyleSheet("color: #34d399;")
        name_l.addWidget(self.slip_label)

        name_l.addStretch(1)

        h.addWidget(name_col)


       

        # 标记图：改为渲染 MARKER_IMG 图片（3D 点云暂注释掉，代码先留着）
        # self.marker_view = PointCloudWidget()
        # marker_tile = self._tile("点云图", self.marker_view)
        self.marker_view = ImageLabel()
        self.marker_view.set_sensor_sn(self.sn)
        marker_tile = self._tile("标记图", self.marker_view)

        # 深度图：仅 2D 色图（3D 切换暂注释掉，代码先留着）
        self.depth_view = DepthViewWidget()
        self.depth_view.set_sensor_sn(self.sn)
        depth_tile = self._tile("深度图", self.depth_view)

          # 原图 + Fx/Fy/Fz（叠加在原图左上角）
        self.raw_view = ImageLabel()
        self.raw_view.set_sensor_sn(self.sn)

        raw_tile = self._tile("原图", self.raw_view)


        # # 原图
        # self.depth_view_2D = ImageLabel()
        # raw_tile = self._tile("warp image", self.depth_view_2D)

        # GF515 系列传感器输出图像朝向相反（ABCD -> CBAD），按 SN 前缀启用修正，
        # 使 2D 原图、3D 深度曲面与点云位移都还原到正确朝向；其它型号不受影响。
        # orient_fix = self.sn.upper().startswith("GF515")
        # self.depth_view_2D.set_orientation_fix(orient_fix)
        # self.depth_view.set_orientation_fix(orient_fix)
        # self.marker_view.set_orientation_fix(orient_fix)
        # 折线图（Fx/Fy/Fz 共用一张，数值在右侧竖向排列）：随行高伸缩
        self.force_plots = ForcePlots()
        self.force_plots.setMinimumHeight(72)

        # 右侧数据列：仅放力折线图（滑动状态已移至名称列 tag 下方）
        right_col = QWidget()
        rc_l = QVBoxLayout(right_col)
        rc_l.setContentsMargins(0, 0, 0, 0)
        rc_l.setSpacing(4)
        rc_l.addWidget(self.force_plots, 1)

        h.addWidget(raw_tile, 3)
        h.addWidget(marker_tile, 3)
        h.addWidget(depth_tile, 3)


        h.addWidget(right_col, 4)

        v.addLayout(h, 1)

    def _tile(self, title, view, overlay=None,
              overlay_align=Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft):
        w = QWidget()
        l = QVBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        # l.setSpacing(3)
        cap = QLabel(title)
        cap.setObjectName("TileCaption")
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # l.addWidget(cap)
        if overlay is not None:
            body = QWidget()
            g = QGridLayout(body)
            g.setContentsMargins(0, 0, 0, 0)
            g.setSpacing(0)
            g.addWidget(view, 0, 0)
            g.addWidget(overlay, 0, 0, overlay_align)
            # 让图像填满 body，而不是被 Ignored 尺寸策略压到最小尺寸
            g.setColumnStretch(0, 1)
            g.setRowStretch(0, 1)
            l.addWidget(body, 1)
        else:
            l.addWidget(view, 1)
        return w

    def set_loading(self, loading):
        if loading:
            self.invalidate_overlay_mask()
        for view in (self.raw_view, self.depth_view, self.marker_view):
            view.set_loading(loading)

    def set_no_signal(self):
        """无新帧：清空画面与状态，显式显示“无信号”而不是停留在最后一帧。"""
        self.invalidate_overlay_mask()
        for view in (self.raw_view, self.depth_view, self.marker_view):
            view.set_no_signal()
        self.fps_label.setText("无信号")
        self.fps_label.setStyleSheet("color: #f87171; font-weight: 700;")
        self.slip_label.setText("●\n--")
        self.slip_label.setStyleSheet("color: #475569;")
        self.force_plots.reset()

    # 3D 切换暂注释掉，默认只渲染 2D（代码先留着）
    # def set_depth_mode(self, mode):
    #     """切换深度图显示模式（"2d" / "3d"）。"""
    #     self.depth_view.set_mode(mode)

    def set_force_visibility(self, visible):
        """按表头复选框状态显示/隐藏各力曲线。"""
        self.force_plots.set_visible_axes([k for k, on in visible.items() if on])

    def _warped_mask_model_path(self):
        """按 WTUVL 后首位数字选模型：1/2 -> thumb_index，3 -> index_finger。"""
        suffix = self.sn.upper()[len("WTUVL"):]
        digit = next((ch for ch in suffix if ch.isdigit()), None)
        try:
            from app import warped_img_mask

            if digit in ("1", "2"):
                return str(warped_img_mask.THUMB_INDEX_MODEL)
            if digit == "3":
                return str(warped_img_mask.INDEX_FINGER_MODEL)
            return None  # 其它 SN 走默认模型或环境变量指定
        except Exception:
            return None

    def invalidate_overlay_mask(self):
        """连接、断流或校准后清空遮层，下一帧只重新计算一次。"""
        self._cached_mask = None
        self._cached_boxes = None
        self._mask_requested = False
        self._mask_unavailable = False
        self._latest_img = None
        if self._mask_thread is not None:
            self._mask_epoch = self._mask_thread.snapshot_seq()
            self._mask_thread.clear()
        else:
            self._mask_epoch += 1

    def _on_mask_ready(self, seq, mask, boxes=None):
        if seq <= self._mask_epoch:
            return
        self._mask_requested = False
        pending = self._latest_img
        self._latest_img = None
        if mask is not None:
            self._cached_mask = mask
            self._cached_boxes = boxes
            if pending is not None:
                self.raw_view.set_image(self._apply_mask(pending, mask, boxes))
        else:
            # 模型不可用时不逐帧重试，等下次连接/校准再算。
            self._mask_unavailable = True
            if pending is not None:
                self.raw_view.set_image(pending)

    def _apply_mask(self, img, mask, boxes=None):
        from app.warped_img_mask import apply_warped_mask

        return apply_warped_mask(img, mask, boxes=boxes)

    def update_data(self, data):
        # print("UPDATE_DATA", data)
        if VTSDataType.WARPED_IMG in data:
            img = data[VTSDataType.WARPED_IMG]
            # WTUVL 系列按 SN 中 WTUVL 后首位数字裁剪底部无效区域：2 -> 5px，3 -> 10px。
            if img is not None and self.sn.upper().startswith("WTUVL"):
                suffix = self.sn.upper()[len("WTUVL"):]
                digit = next((ch for ch in suffix if ch.isdigit()), None)
                crop_px = {"1": 5,"2": 5, "3": 10}.get(digit, 0)
                if crop_px and getattr(img, "shape", (0,))[0] > crop_px:
                    img = img[:-crop_px]
            if self._mask_thread is not None and self._cached_mask is not None:
                # 遮层与检测框只算一次，之后每帧只做廉价的像素叠加与画框。
                self.raw_view.set_image(
                    self._apply_mask(img, self._cached_mask, self._cached_boxes)
                )
            else:
                if self._mask_thread is not None and img is not None:
                    if not self._mask_requested and not self._mask_unavailable:
                        self._latest_img = img.copy()
                        self._mask_requested = True
                        self._mask_thread.request_mask(self._latest_img)
                    elif self._mask_requested:
                        self._latest_img = img.copy()
                self.raw_view.set_image(img)
        if VTSDataType.DEPTH_MAP in data:
            self.depth_view.set_depth(data[VTSDataType.DEPTH_MAP])
        if VTSDataType.MARKER_IMG in data:
            self.marker_view.set_image(data[VTSDataType.MARKER_IMG])
        # 3D 点云渲染暂注释掉，改用上面的 MARKER_IMG 图片（代码先留着）
        # if (
        #     VTSDataType.MARKER_ORIGIN_VECTOR in data
        #     and VTSDataType.XYZ_VECTOR in data
        # ):
        #
        #     # delta_xyz 取点云自身的三维位移（XYZ_VECTOR - MARKER_ORIGIN_VECTOR），
        #     # 这样整体箭头与点云共用同一坐标系，包含 z 轴变化并随旋转更新。
        #     try:
        #         from app.widgets.point_cloud_view import _to_nx3
        #         _org3 = _to_nx3(data[VTSDataType.MARKER_ORIGIN_VECTOR])
        #         _cur3 = _to_nx3(data[VTSDataType.XYZ_VECTOR])
        #         if _org3 is not None and _cur3 is not None:
        #             _n = min(_org3.shape[0], _cur3.shape[0])
        #             delta_xyz = _cur3[:_n] - _org3[:_n]
        #         else:
        #             delta_xyz = np.array(data[VTSDataType.MARKER_CURRENT_VECTOR]) - np.array(data[VTSDataType.MARKER_ORIGIN_VECTOR])
        #     except Exception:
        #         delta_xyz = np.array(data[VTSDataType.MARKER_CURRENT_VECTOR]) - np.array(data[VTSDataType.MARKER_ORIGIN_VECTOR])
        #     self.marker_view.set_points(
        #         data[VTSDataType.MARKER_ORIGIN_VECTOR],
        #         data[VTSDataType.XYZ_VECTOR],
        #         delta_xyz,
        #     )
        if VTSDataType.FORCE6D_VECTOR in data:
            f = data[VTSDataType.FORCE6D_VECTOR]
            if f is not None and len(f) >= 6:
                self.force_plots.update_data(f)
        if VTSDataType.SLIP_STATE in data:
            self._set_slip(data[VTSDataType.SLIP_STATE])

    def _set_slip(self, state):
        if state is None:
            return
        name = state.name if hasattr(state, "name") else str(state)
        upper = name.upper()
        if "SLIP" in upper:
            self.slip_label.setStyleSheet("color: #f87171;")
        elif "UNSTABLE" in upper:
            self.slip_label.setStyleSheet("color: #fbbf24;")
        else:
            self.slip_label.setStyleSheet("color: #34d399;")
        self.slip_label.setText(f"●\n{name}")

    def set_fps(self, fps):
        self.fps_label.setStyleSheet("color: #94a3b8;")
        if fps is None:
            self.fps_label.setText("帧率: --")
        else:
            self.fps_label.setText(f"帧率: {fps:.1f}")

    def release_resources(self):
        thread = getattr(self, "_mask_thread", None)
        if thread is not None:
            self.invalidate_overlay_mask()
            try:
                thread.mask_ready.disconnect(self._on_mask_ready)
            except Exception:
                pass
            thread.stop()
            self._mask_thread = None
        depth_view = getattr(self, "depth_view", None)
        if depth_view is not None and hasattr(depth_view, "release_resources"):
            depth_view.release_resources()


def _chunk(seq, n):
    """把序列切成若干长度不超过 n 的小块。"""
    return [seq[i:i + n] for i in range(0, len(seq), n)]


# 3D 切换表头暂注释掉，默认只渲染 2D（代码先留着）
# class _ClickableHeaderCell(QLabel):
#     """可点击的表头单元格（用于深度图 2D/3D 切换）。"""
#
#     clicked = pyqtSignal()
#
#     def __init__(self, text, parent=None):
#         super().__init__(text, parent)
#         self.setCursor(Qt.CursorShape.PointingHandCursor)
#         self.setProperty("clickable", True)
#
#     def mousePressEvent(self, event):
#         self.clicked.emit()
#         super().mousePressEvent(event)


class MultiSensorViewer(QWidget):
    """按页显示传感器：每页最多 PAGE_SIZE 个，滚轮或右侧滑块翻页。"""

    PAGE_SIZE = 5  # 单页最多显示的传感器数量

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("MultiSensorViewer")
        self.setStyleSheet(
            "#MultiSensorViewer { background-color: #0a0f1a; }"
        )
        self._rows = {}   # sn -> SensorRowWidget
        self._sns = []    # 当前传感器序列号（有序，用于分页）
        # 3D 切换暂注释掉，默认只渲染 2D（代码先留着）
        # self._depth_3d = False  # 深度图显示模式：False=2D（默认），True=3D
        # self._depth_header = None  # 深度图表头单元格（可点击切换）

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._stack = QStackedWidget()
        self._scroll = QScrollBar(Qt.Orientation.Vertical)
        self._scroll.setSingleStep(1)
        self._scroll.setPageStep(1)
        self._scroll.valueChanged.connect(self._stack.setCurrentIndex)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(0)
        left.addWidget(self._build_header())
        left.addWidget(self._stack, 1)

        body.addLayout(left, 1)
        body.addWidget(self._scroll)
        outer.addLayout(body)

    def _build_header(self):
        """表头：列宽与下方 SensorRowWidget 的列保持一致。

        深度图固定显示 2D（3D 切换已注释掉）。
        """
        header = QFrame()
        header.setObjectName("TableHeader")
        h = QHBoxLayout(header)
        # 页面边距已去掉，表头左右同样不留边距，保证与每行对齐
        h.setContentsMargins(0, 6, 0, 6)
        h.setSpacing(8)

        name = QLabel("传感器")
        name.setObjectName("TableHeaderCell")
        name.setFixedWidth(100)
        name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(name)

        # 前两列固定表头
        for title, stretch in (
            ("warp image", 3),
            ("marker点图", 3),
        ):
            lab = QLabel(title)
            lab.setObjectName("TableHeaderCell")
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            h.addWidget(lab, stretch)

        # 深度图表头：仅 2D（3D 切换暂注释掉，代码先留着）
        # self._depth_header = _ClickableHeaderCell("深度图 2D")
        # self._depth_header.setObjectName("TableHeaderCell")
        # self._depth_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # self._depth_header.clicked.connect(self._toggle_depth_mode)
        # h.addWidget(self._depth_header, 3)
        depth_header = QLabel("深度图")
        depth_header.setObjectName("TableHeaderCell")
        depth_header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        h.addWidget(depth_header, 3)

        # 最后一列：力，复选框控制各曲线显示，文字/勾选框颜色与数值一致
        force_header = QWidget()
        fh = QHBoxLayout(force_header)
        fh.setContentsMargins(0, 0, 0, 0)
        fh.setSpacing(6)
        lab = QLabel("力")
        lab.setObjectName("TableHeaderCell")
        lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
        fh.addWidget(lab)
        checks_l = QHBoxLayout()
        checks_l.setContentsMargins(0, 0, 0, 0)
        checks_l.setSpacing(1)
        self._force_checks = {}
        for key, text in (("fx", "Fx"), ("fy", "Fy"), ("fz", "Fz")):
            color = FORCE_COLORS[key]
            cb = QCheckBox(text)
            cb.setCursor(Qt.CursorShape.PointingHandCursor)
            cb.setStyleSheet(
                f"QCheckBox {{ color: {color}; font-size: 11px; font-weight: 700; }}"
                f"QCheckBox::indicator {{ width: 12px; height: 12px; }}"
                f"QCheckBox::indicator:unchecked {{ border: 1px solid {color}; "
                "background-color: transparent; }"
                f"QCheckBox::indicator:checked {{ border: 1px solid {color}; "
                f"background-color: {color}; }}"
            )
            cb.setChecked(True)
            cb.toggled.connect(self._apply_force_visibility)
            self._force_checks[key] = cb
            checks_l.addWidget(cb)
        fh.addLayout(checks_l)
        h.addWidget(force_header, 4)

        # 3D 切换暂注释掉，无需同步表头状态
        # self._sync_depth_header()
        return header

    # 3D 切换暂注释掉，默认只渲染 2D（代码先留着）
    # def _toggle_depth_mode(self):
    #     """切换所有深度图（含后续新增行）的 2D / 3D 显示模式。"""
    #     self._depth_3d = not self._depth_3d
    #     mode = "3d" if self._depth_3d else "2d"
    #     self._sync_depth_header()
    #     for row in self._rows.values():
    #         row.set_depth_mode(mode)
    #
    # def _sync_depth_header(self):
    #     """同步深度图表头文案与高亮（反映当前 2D/3D 状态）。"""
    #     if self._depth_header is None:
    #         return
    #     self._depth_header.setText("深度图 3D" if self._depth_3d else "深度图 2D")
    #     self._depth_header.setProperty("active", self._depth_3d)
    #     # 触发样式刷新
    #     self._depth_header.style().unpolish(self._depth_header)
    #     self._depth_header.style().polish(self._depth_header)

    def _apply_force_visibility(self):
        """表头复选框状态同步到所有行（含当前显示与后续新建的行）。"""
        visible = {key: cb.isChecked() for key, cb in self._force_checks.items()}
        for row in self._rows.values():
            row.set_force_visibility(visible)

    def wheelEvent(self, ev):
        # 滚轮翻页：下滑下一页，上滑上一页
        if self._scroll.maximum() <= 0:
            super().wheelEvent(ev)
            return
        dy = ev.angleDelta().y()
        if dy < 0:
            self._scroll.setValue(self._scroll.value() + 1)
        elif dy > 0:
            self._scroll.setValue(self._scroll.value() - 1)
        else:
            super().wheelEvent(ev)
        ev.accept()

    def set_sensors(self, sns):
        self._sns = list(sns)
        self._rebuild()

    def remove_sensor(self, sn):
        if sn in self._sns:
            self._sns.remove(sn)
        self._rebuild()

    def _rebuild(self):
        # 清空旧页面与行（先释放 3D 控件独占的 GL 资源）
        for row in self._rows.values():
            row.release_resources()
        while self._stack.count() > 0:
            w = self._stack.widget(0)
            self._stack.removeWidget(w)
            w.deleteLater()
        self._rows.clear()

        # 每页最多 PAGE_SIZE 个，不足时行会自动拉伸填满页面
        for page_sns in _chunk(self._sns, self.PAGE_SIZE):
            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 0, 0, 0)
            pl.setSpacing(0)
            for i, sn in enumerate(page_sns):
                row = SensorRowWidget(sn)
                if i == len(page_sns) - 1:
                    row.setProperty("last", True)
                    row.style().unpolish(row)
                    row.style().polish(row)
                self._rows[sn] = row
                pl.addWidget(row, 1)
            self._stack.addWidget(page)

        n = self._stack.count()
        self._scroll.setRange(0, max(0, n - 1))
        self._scroll.setVisible(n > 1)
        self._scroll.setValue(0)

        # 新建的行需继承力曲线显隐状态（深度图 2D/3D 切换暂注释掉）
        # mode = "3d" if self._depth_3d else "2d"
        # for row in self._rows.values():
        #     row.set_depth_mode(mode)
        self._apply_force_visibility()

    def update_data(self, sn, data):
        row = self._rows.get(sn)
        if row is not None:
            row.update_data(data)

    def invalidate_overlay_mask(self, sn):
        """校准完成：清掉旧遮层，下一帧重新计算一次。"""
        row = self._rows.get(sn)
        if row is not None:
            row.invalidate_overlay_mask()

    def set_fps(self, sn, fps):
        row = self._rows.get(sn)
        if row is not None:
            row.set_fps(fps)

    def set_loading(self, sns, loading):
        for sn in sns:
            row = self._rows.get(sn)
            if row is not None:
                row.set_loading(loading)

    def set_no_signal(self, sn):
        row = self._rows.get(sn)
        if row is not None:
            row.set_no_signal()

    def reset(self):
        self._sns = []
        self._rebuild()

    def sensor_sns(self):
        return list(self._sns)

    def count(self):
        return len(self._rows)
