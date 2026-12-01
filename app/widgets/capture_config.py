# coding=utf-8
"""数据采集「配置项」组件（独立 widget，供主界面侧栏复用）。

只负责「配置 + 录制控制」：接收 DevicePanel 检测到的 SN → 为手指选 SN
（GF515 / WTUVL 灵巧手）→ 用「开始保存/停止保存」录制 episode。开始/停止采集与重新标定
统一由 DevicePanel 顶部的「开始/停止/校准」按钮触发（宿主调用本组件方法）。
不包含实时预览画面（预览由 MultiSensorViewer 负责）。设备检测交由
DevicePanel 的刷新按钮。

采集所需的 Worker / 手指标定组件 / 文案由 app.capture_engine 提供
（与 app/sensor_worker.py 同类的纯逻辑模块，不含界面）。
"""
import os
import time

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QLineEdit,
    QGroupBox,
    QFormLayout,
    QScrollArea,
    QMessageBox,
    QFileDialog,
    QSizePolicy,
)
from PyQt6.QtCore import pyqtSignal, Qt, QSize

from app.capture_engine import (
    CONFIG_DIR,
    DATA_DIR,
    SAVE_TYPES,
    ColorCheckBox,
    DataCaptureWorker,
    FingerAssignWidget,
    _RETRANSLATE,
    _sanitize_name,
    tr,
)
from app.sensor_categories import category_for_sn

# 灵巧手（GF515 / WTUVL）才需要「左右手 / 手指」标定与配置导入；其它型号
# （如 GF225 / GF220）直接以 SN 录制。类别定义统一复用 app.sensor_categories。
_HAND_CATEGORY = "hand"

# 采集配置面板宽度：同时作为最小/最大值，使面板固定在该宽度
CAPTURE_PANEL_WIDTH = 400


def _is_hand_fleet(sns):
    """已连接传感器是否全部为灵巧手（GF515 / WTUVL；空列表视为否）。"""
    return bool(sns) and all(category_for_sn(s) == _HAND_CATEGORY for s in sns)


class _PathLabel(QLabel):
    """保存路径标签：按面板可用宽度折行，不把长路径撑宽 ScrollArea。

    QLabel 默认 sizeHint()/minimumSizeHint() 都会按整行文本计算宽度；即使开启
    wordWrap，QFormLayout 仍会按这个宽度分配字段列，导致路径不换行并出现横向
    滚动条。这里把水平 size policy 设为 Ignored、两个 hint 的宽度归零，让标签
    使用布局分配到的实际宽度，由 QLabel 的 heightForWidth() 自动折行。
    """

    def __init__(self, parent=None):
        super().__init__("", parent)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def sizeHint(self):
        hint = super().sizeHint()
        hint.setWidth(0)
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint


class _SelectAllCheckBox(ColorCheckBox):
    """全选复选框：修正自绘内容与原生点击热区/尺寸不一致的问题。"""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        s = super().sizeHint()
        w = (self._BOX + self._GAP
             + self.fontMetrics().horizontalAdvance(self.text()) + 6)
        return QSize(max(s.width(), w), s.height())

    def hitButton(self, pos):
        # 自绘的勾选框与文字都落在整个控件区域内，均可点击
        return self.rect().contains(pos)


class _SaveTypeGroupBox(QGroupBox):
    """保存数据类型分组框：框内右上角放一个「全选」复选框。

    只负责把复选框定位到框内右上角，不改变 QGroupBox 的边框与 title 样式。
    """

    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.select_all = _SelectAllCheckBox(tr("save_select_all"), self)
        self.select_all.setMinimumHeight(20)
        self._place_select_all()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_select_all()

    def _place_select_all(self):
        w = self.select_all.sizeHint().width()
        self.select_all.setFixedWidth(w)
        self.select_all.move(self.width() - w - 12, 20)
        # 类型复选框被布局拉伸到整行且层级更高，会把全选框压在下面
        self.select_all.raise_()

    def retranslate(self):
        self.select_all.setText(tr("save_select_all"))
        self._place_select_all()


class CaptureConfigWidget(QWidget):
    """实时预览之外的全部数据采集配置与录制控制。

    布局：标题行（标题 + 收起 + 语言切换）+ 按钮行 + 手指标定 +
    存储设置 + 保存内容 + 任务录制 + 底部状态行，整体可滚动。
    """

    # 出流状态变化（bool）
    streaming_ready = pyqtSignal(bool)
    # episode 状态变化 (bool on, str desc)
    episode_ready = pyqtSignal(bool, str)
    # 采集线程运行态变化；宿主据此复用顶部「开始/停止/校准」按钮
    capture_state_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CaptureConfig")

        self._worker = None
        self._starting = False   # 启动流程进行中（含基线确认弹窗）→ 防重复触发
        self._sns = []  # 由 DevicePanel 注入的已扫描 SN（用于 UI / 手指标定）
        # 出流校验以渲染线程（Host 的 SensorWorker）为准，而不是扫描列表：
        # 只有真正在渲染出流的传感器才参与采集。为 None 表示宿主未接管，
        # 此时退回扫描列表，保证本组件脱离宿主仍可独立使用。
        self._rendering_sns_cb = None
        self._rendering_streaming = None
        # 逐路出流状态提供者：{sn: 是否连接成功且近期有数据}，用于开始保存前校验
        self._sensor_streaming_cb = None
        # 渲染线程 worker 表提供者：采集复用同一台设备，避免二次开相机
        self._sensor_workers_cb = None
        self._hand_device = False  # 当前设备是否均为灵巧手（决定是否显示手指标定）
        self._finger_widget = FingerAssignWidget()

        self._setup_ui()
        self._refresh_path()
        self.setMinimumWidth(CAPTURE_PANEL_WIDTH)
        self.setMaximumWidth(CAPTURE_PANEL_WIDTH)
        _RETRANSLATE.append(self.retranslate)

    def _setup_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 内容区（可滚动，窗口矮时仍能操作全部配置）
        content = QWidget()
        v = QVBoxLayout(content)
        v.setContentsMargins(16, 14, 16, 14)
        v.setSpacing(10)

        # 标题行：标题
        self._title = QLabel(tr("app_title"))
        self._title.setObjectName("panelTitle")
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.addWidget(self._title)
        self.help_btn = QPushButton("?")
        self.help_btn.setObjectName("HelpBtn")
        self.help_btn.setFixedSize(22, 22)
        self.help_btn.setToolTip(tr("panel_subtitle"))
        self.help_btn.setCursor(Qt.CursorShape.WhatsThisCursor)
        title_row.addWidget(self.help_btn)
        title_row.addStretch(1)
        v.addLayout(title_row)

        # self._sub = QLabel(tr("panel_subtitle"))
        # self._sub.setObjectName("panelSub")
        # self._sub.setWordWrap(True)
        # v.addWidget(self._sub)
        # v.addSpacing(4)

        # 导入配置仅灵巧手显示；采集/停止/重新标定统一由顶部工具栏控制
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.import_btn = QPushButton(tr("btn_import"))
        self.import_btn.setVisible(False)  # 灵巧手才显示，由 set_devices 控制
        self.import_btn.clicked.connect(self._import_config)
        btn_row.addWidget(self.import_btn)
        btn_row.addStretch(1)
        v.addLayout(btn_row)

        v.addWidget(self._finger_widget)
        self._finger_widget.setVisible(False)  # 灵巧手才显示，由 set_devices 控制

        # 存储设置：选择文件夹路径（输入框可粘贴路径，也可用「浏览」选择）
        self._store = QGroupBox(tr("store_title"))
        self._store_form = QFormLayout(self._store)
        self._store_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(tr("folder_placeholder"))
        self.folder_edit.textChanged.connect(self._refresh_path)
        self.browse_btn = QPushButton(tr("btn_browse"))
        self.browse_btn.clicked.connect(self._browse_folder)
        folder_row.addWidget(self.folder_edit, 1)
        folder_row.addWidget(self.browse_btn)
        self._folder_label = QLabel(tr("label_folder"))
        self._store_form.addRow(self._folder_label, folder_row)
        self.path_label = _PathLabel()
        self.path_label.setObjectName("panelSub")
        self._store_form.addRow(tr("label_path"), self.path_label)
        v.addWidget(self._store)

        # 保存内容：每类数据一个复选框；采集线程按勾选向 SDK 请求数据类型
        self._save_box = _SaveTypeGroupBox(tr("save_group"))
        self._save_box.select_all.toggled.connect(self._on_select_all_toggled)
        save_col = QVBoxLayout(self._save_box)
        # save_col.setSpacing(6)
        self._save_checks = {}
        for key in SAVE_TYPES:
            cb = ColorCheckBox(tr(f"save_{key}"))
            cb.setMinimumHeight(20)   # 自绘 18px 勾选框上下留白，避免贴边裁切
            cb.setChecked(key  in ("CALIBRATE_IMG", "WARPED_IMG"))   # 默认勾 CALIBRATE_IMG WARPED_IMG
            cb.toggled.connect(self._push_spec)
            cb.toggled.connect(self._refresh_select_all)
            self._save_checks[key] = cb
            save_col.addWidget(cb)
        self._refresh_select_all()
        v.addWidget(self._save_box)

        # 任务录制（episode）
        self._seg = QGroupBox(tr("seg_title"))
        seg_form = QFormLayout(self._seg)
        seg_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        seg_btn_row = QHBoxLayout()
        seg_btn_row.setSpacing(8)
        self.seg_start_btn = QPushButton(tr("btn_seg_start"))
        self.seg_end_btn = QPushButton(tr("btn_seg_end"))
        self.seg_start_btn.setEnabled(False)
        self.seg_end_btn.setEnabled(False)
        self.seg_start_btn.clicked.connect(self._seg_start)
        self.seg_end_btn.clicked.connect(self._seg_stop)
        seg_btn_row.addWidget(self.seg_start_btn)
        seg_btn_row.addWidget(self.seg_end_btn)
        seg_btn_row.addStretch(1)
        seg_form.addRow("", seg_btn_row)
        self.seg_hint = QLabel(tr("seg_hint_idle"))
        self._seg_hint_key = "seg_hint_idle"
        self.seg_hint.setObjectName("panelSub")
        self.seg_hint.setWordWrap(True)
        seg_form.addRow("", self.seg_hint)
        v.addWidget(self._seg)

        v.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        outer.addWidget(scroll, 1)

        # 底部状态行（标定/出流进度、错误提示）：始终可见
        self.status = QLabel(tr("status_ready"))
        self.status.setObjectName("panelSub")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)

    def _browse_folder(self):
        """通过系统对话框选择保存文件夹。"""
        folder = QFileDialog.getExistingDirectory(
            self, tr("folder_dialog_title"), self.folder_edit.text().strip() or DATA_DIR)
        if folder:
            self.folder_edit.setText(os.path.normpath(folder))

    def _refresh_path(self):
        folder = self.folder_edit.text().strip()
        self.path_label.setText(
            os.path.abspath(os.path.expanduser(folder)) + os.sep if folder else "")

    # -- 文案刷新（语言切换回调，由 capture_engine 统一触发）--
    def retranslate(self):
        """语言切换时刷新本组件所有静态文案。"""
        self._title.setText(tr("app_title"))
        self._sub.setText(tr("panel_subtitle"))
        self.import_btn.setText(tr("btn_import"))
        self._store.setTitle(tr("store_title"))
        self._folder_label.setText(tr("label_folder"))
        self.folder_edit.setPlaceholderText(tr("folder_placeholder"))
        self.browse_btn.setText(tr("btn_browse"))
        self._store_form.labelForField(self.path_label).setText(tr("label_path"))
        self._save_box.setTitle(tr("save_group"))
        self._save_box.retranslate()
        for key, cb in self._save_checks.items():
            cb.setText(tr(f"save_{key}"))
        self._seg.setTitle(tr("seg_title"))
        self.seg_start_btn.setText(tr("btn_seg_start"))
        self.seg_end_btn.setText(tr("btn_seg_end"))
        self.seg_hint.setText(tr(self._seg_hint_key))
        if self._worker is None:
            self.status.setText(tr("status_ready"))

    # -- 设备来源（来自 DevicePanel 的扫描结果）--
    def set_devices(self, sns):
        """注入扫描到的 SN，并按设备类别决定「左右手指标定 / 导入配置」的显隐。

        - 更新手指标定下拉框的可选项；
        - 仅当全部传感器均为灵巧手（GF515 / WTUVL）时，才显示左右手指标定与导入配置按钮
          （其它型号如 GF225 / GF220 不需要手指映射，直接以 SN 录制）；
        - 这里只是扫描列表，真正的出流/采集 SN 以宿主渲染线程为准。
        """
        sns = list(sns or [])
        self._sns = sns
        self._finger_widget.set_sns(sns)
        hand = _is_hand_fleet(sns)
        self._hand_device = hand
        self._finger_widget.setVisible(hand)
        self.import_btn.setVisible(hand)
        self._refresh_recording_ui()

    # -- 渲染线程（出流）状态：由宿主 ViewerPage 注入 --
    def set_rendering_sns_provider(self, cb):
        """注入回调，返回渲染线程当前真正在出流的 SN 列表。

        出流校验以渲染线程为准：扫描到但未连接/未出流的 SN 不应被采集。
        """
        self._rendering_sns_cb = cb

    def set_sensor_streaming_provider(self, cb):
        """注入回调，返回 {sn: bool}：已连接传感器是否连接成功且正在出流。

        与「正在出流的 SN 列表」不同，这里包含所有已连接传感器，未连接成功
        的那几台也会被列出（值为 False），供「开始保存」前逐路校验。
        """
        self._sensor_streaming_cb = cb

    def set_rendering_streaming(self, on):
        """宿主通知渲染线程出流状态变化（SensorWorker 启动/停止）。"""
        self._rendering_streaming = bool(on)
        self._refresh_recording_ui()

    def mark_sensor_no_signal(self, sn):
        """某路渲染线程无新帧：只标记该路，不停止采集也不影响其它路保存。"""
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.mark_no_signal(sn)

    def set_sensor_workers_provider(self, cb):
        """注入渲染线程 worker 表提供者。

        采集线程复用渲染线程已打开的设备（同一台相机不能并发打开）：
        由宿主返回 {sn: SensorWorker}；未提供时采集线程自行打开设备。
        """
        self._sensor_workers_cb = cb

    def _sensor_workers(self):
        """渲染线程 worker 表（None 表示独立打开设备）。"""
        if self._sensor_workers_cb is None:
            return None
        try:
            return self._sensor_workers_cb() or None
        except Exception:
            return None

    def _streaming_sns(self):
        """当前渲染线程真正在出流的 SN 列表。"""
        if self._rendering_sns_cb is None:
            return list(self._sns)
        try:
            return list(self._rendering_sns_cb() or [])
        except Exception:
            return []

    def _not_streaming_sns(self):
        """已连接但尚未成功出流的 SN（连接中 / 连接失败 / 无信号）。"""
        if self._sensor_streaming_cb is None:
            return []
        try:
            status = self._sensor_streaming_cb() or {}
        except Exception:
            return []
        return [sn for sn, ok in status.items() if not ok]

    def _streaming_active(self):
        """外侧渲染线程是否在出流（决定「开始保存」能否点击）。

        宿主接管时以渲染线程为准：只要有出流就允许开始保存，不再依赖
        采集线程是否已启动；宿主未接管时退回采集线程自身状态。
        """
        if self._rendering_streaming is not None:
            return bool(self._rendering_streaming and self._streaming_sns())
        return self._worker is not None and self._worker.isRunning()

    def _import_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, tr("import_dialog_title"),
            CONFIG_DIR, tr("import_filter"))
        if not path:
            return
        ok, msg = self._finger_widget.import_config(path)
        if ok:
            self.status.setText(msg)
        else:
            QMessageBox.warning(self, tr("import_warn_title"), msg)

    # -- 供宿主顶部工具栏复用（替代原有的面板内三个按钮）--
    def start_capture(self):
        """对应顶部「开始」：开始采集。"""
        self._start()

    def stop_capture(self):
        """对应顶部「停止」：停止采集，渲染出流不受影响。"""
        self._shutdown()

    def recalibrate(self):
        """对应顶部「校准」：重新标定采集基线。"""
        self._recalibrate()

    def _start(self):
        # 防重入：整个启动流程（含设备校验与线程启动）期间只允许一次。
        if self._starting or (self._worker is not None and self._worker.isRunning()):
            return
        self._starting = True
        try:
            # 出流校验以渲染线程为准：只采集真正在渲染出流的传感器，
            # 扫描到但未连接（未出流）的 SN 不参与采集。
            sensors_sn = self._streaming_sns()
            if not sensors_sn:
                QMessageBox.warning(self, tr("start_no_device_title"),
                                    tr("start_no_device_msg"))
                return
            if self._hand_device:
                labels = self._finger_widget.labels_for(sensors_sn)
            else:
                labels = list(sensors_sn)
            if self._hand_device:
                self._finger_widget.save_config()
            # 复用渲染线程已打开的设备（同一台相机不能并发打开）
            self._worker = DataCaptureWorker(
                sensors_sn, labels, sensor_workers=self._sensor_workers())
            self._worker.status.connect(self._on_status)
            self._worker.streaming.connect(self._on_streaming)
            self._worker.streaming.connect(self.streaming_ready.emit)
            self._worker.episode_changed.connect(self._on_episode)
            self._worker.episode_changed.connect(self.episode_ready.emit)
            self._worker.finished.connect(self._on_finished)
            self._push_spec()  # 注入当前渲染模式，出流第一帧就按正确模式跑
            self._worker.start()
            self.capture_state_changed.emit(True)
            if self._hand_device:
                self._finger_widget.set_enabled(False)
            self.status.setText(tr("starting"))
        finally:
            self._starting = False

    def _shutdown(self):
        if self._worker is not None:
            self._worker.request_stop()
        self.capture_state_changed.emit(False)
        self.setFocus()

    def is_running(self):
        """采集是否正在进行（数据线程在运行 = 正在出流/采集）。"""
        return self._worker is not None and self._worker.isRunning()

    def has_active_episode(self):
        """是否正在录制 episode（落盘中）。"""
        return (self._worker is not None and self._worker.isRunning()
                and self._worker.episode_active())

    def discard_recording(self):
        """请求丢弃当前正在录制的 episode（停止采集时直接删除，不落盘）。"""
        if self._worker is not None and self._worker.isRunning():
            self._worker.discard_episode()

    def stop_active_episode(self, wait_ms=5000):
        """停止正在录制的 episode，效果等同点击「停止保存」。

        宿主停止渲染流输出时调用：若正在保存数据，则走与「停止保存」按钮
        相同的收尾逻辑，并等待 episode 真正结束（写盘队列排空、mp4/npy/csv
        关闭、meta.json 重写为 completed）后再返回，避免数据尚未落盘就停流。
        返回本次是否确实结束了一个正在录制的 episode。
        """
        worker = self._worker
        if worker is None or not worker.isRunning():
            return False
        # 即便尚未进入录制（预热期间刚点了「开始保存」），也要撤销待处理的
        # 开始请求，避免随后 shutdown 时创建出没有任何数据的空 episode。
        self._seg_stop()
        if not worker.episode_active():
            return False
        deadline = time.monotonic() + wait_ms / 1000.0
        while worker.episode_active() and time.monotonic() < deadline:
            worker.wait(50)
        if worker.episode_active():
            self.status.setText(tr("episode_flush_timeout"))
            return False
        return True

    def shutdown(self):
        """关闭时调用：停采集 worker 线程并等待其释放传感器。"""
        if self._worker is not None:
            self._worker.request_stop()
            if self._worker.isRunning():
                if not self._worker.wait(5000):
                    self.status.setText(tr("shutdown_timeout"))
        self._worker = None
        self.capture_state_changed.emit(False)
        self._finger_widget.set_enabled(True)
        self._refresh_recording_ui()

    # -- episode 录制动作 --
    def _seg_start(self):
        # 先逐路校验：已连接的传感器必须全部有数据出流（连接成功）
        not_streaming = self._not_streaming_sns()
        if not_streaming:
            QMessageBox.warning(
                self, tr("stream_check_title"),
                tr("stream_check_msg", sns="、".join(str(sn) for sn in not_streaming)))
            return
        if not self._streaming_active():
            return
        if not self.folder_edit.text().strip():
            QMessageBox.warning(self, tr("seg_no_task_title"),
                                tr("seg_no_task_msg"))
            return
        if not any(cb.isChecked() for cb in self._save_checks.values()):
            QMessageBox.warning(self, tr("start_no_type_title"),
                                tr("start_no_type_msg"))
            return
        # 外设有出流即可保存：采集线程尚未启动时按需拉起（出流已校验通过）
        if self._worker is None or not self._worker.isRunning():
            self._start()
            if self._worker is None or not self._worker.isRunning():
                return
        self._push_spec()
        self._worker.start_episode()
        self.setFocus()

    def _seg_stop(self):
        if self._worker is None or not self._worker.isRunning():
            return
        self._worker.stop_episode()
        self.setFocus()

    def _on_select_all_toggled(self, checked):
        """全选复选框：勾选则全部选中，取消则一个都不选。"""
        for cb in self._save_checks.values():
            if cb.isChecked() != checked:
                cb.blockSignals(True)
                cb.setChecked(checked)
                cb.blockSignals(False)
        self._push_spec()

    def _refresh_select_all(self):
        """但凡有一个类型未勾选，全选复选框就不勾选；全勾上才勾选。"""
        cb = self._save_box.select_all
        all_checked = all(c.isChecked() for c in self._save_checks.values())
        if cb.isChecked() != all_checked:
            cb.blockSignals(True)
            cb.setChecked(all_checked)
            cb.blockSignals(False)

    def _push_spec(self):
        """把当前 UI 的录制选项（保存文件夹 + 勾选的保存内容）推给采集线程。"""
        if self._worker is None:
            return
        save = {k for k, cb in self._save_checks.items() if cb.isChecked()}
        folder = self.folder_edit.text().strip()
        out_dir = os.path.abspath(os.path.expanduser(folder)) if folder else ""
        self._worker.set_spec({
            "task": _sanitize_name(os.path.basename(os.path.normpath(out_dir)), "unnamed")
            if out_dir else "",
            "out_dir": out_dir,
            "save": save,
        })

    def _refresh_recording_ui(self):
        # 出流状态以渲染线程为准；宿主未提供渲染状态时退回采集线程自身判断。
        worker_active = self._worker is not None and self._worker.isRunning()
        streaming = self._streaming_active()
        # 正在录制时必须始终能停止，渲染线程中途停掉也不禁用「停止保存」。
        recording = worker_active and self._worker.episode_active()
        self.seg_start_btn.setEnabled(streaming and not recording)
        self.seg_end_btn.setEnabled(recording)
        if not streaming:
            self._seg_hint_key = "hint_no_stream"
        elif not recording:
            self._seg_hint_key = "hint_ready"
        else:
            self._seg_hint_key = "hint_recording"
        self.seg_hint.setText(tr(self._seg_hint_key))

    # -- 信号槽 --
    def _on_status(self, msg):
        self.status.setText(msg)

    def _on_streaming(self, on):
        self._refresh_recording_ui()

    def _on_episode(self, on, desc):
        if on:
            self.status.setText(tr("episode_recording", desc=desc))
        self._refresh_recording_ui()

    def _recalibrate(self):
        """「重新标定」：SDK 重设背景，深度/marker 基线随下一帧重建。"""
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_recalibrate()
        self.setFocus()

    def _on_finished(self):
        # finished 是 queued 信号：旧采集线程退出时，用户可能已经启动了新线程。
        # 只处理「发出信号者 == 当前线程」，避免旧的迟到信号清空/等待新线程。
        worker = self.sender()
        if worker is None or worker is not self._worker:
            return
        self._worker.wait(5000)
        self._worker = None
        self.capture_state_changed.emit(False)
        self._finger_widget.set_enabled(True)
        # 外侧仍有出流时，「开始保存」继续保持可用
        self._refresh_recording_ui()
