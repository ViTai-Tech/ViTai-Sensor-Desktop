import os
import json

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QComboBox,
    QLabel,
    QGroupBox,
    QSpinBox,
    QGridLayout,
    QMessageBox,
    QFileDialog,
)
from PyQt6.QtCore import pyqtSignal, QTimer, QThread
from pyvitaisdk import VTSDeviceFinder, VTSError

from app.widgets.checkable_combo import CheckableComboBox
from app.sensor_categories import filter_sns_by_category


class DeviceScanWorker(QThread):
    devices_found = pyqtSignal(list)
    scan_error = pyqtSignal(str)

    def run(self):
        try:
            finder = VTSDeviceFinder()
            sns = finder.get_sns()
            self.devices_found.emit(sns)
        except VTSError as e:
            self.scan_error.emit(str(e))
        except Exception as e:
            self.scan_error.emit(str(e))


import sys as _sys


def _get_settings_path():
    if getattr(_sys, "frozen", False):
        d = os.path.dirname(_sys.executable)
    else:
        d = os.path.dirname(os.path.abspath(__file__))
        d = os.path.join(d, "..", "..")
    return os.path.abspath(os.path.join(d, "settings.json"))


SETTINGS_FILE = _get_settings_path()


class DevicePanel(QWidget):
    connect_request = pyqtSignal(list)
    disconnect_request = pyqtSignal()
    start_request = pyqtSignal()
    stop_request = pyqtSignal()
    calibrate_request = pyqtSignal()
    data_capture_request = pyqtSignal()
    back_requested = pyqtSignal()  # 请求返回首页
    devices_scanned = pyqtSignal(list)  # 扫描到的 SN 列表（供采集配置复用，免去重复检测）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DevicePanel")
        self.setFixedHeight(64)
        self._connected = False
        self._streaming = False
        self._had_devices = False
        # 数据采集面板是否展开；顶部按钮始终控制渲染流输出，只由此处 _streaming 驱动
        self._capture_active = False
        self._scan_worker = None
        self._weight_dir = None
        self._category = None  # 当前类别过滤（None=不过滤）
        self._last_raw_sns = None  # 原始（未过滤）SN 列表，用于去抖
        self._setup_ui()
        self._restore_settings()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._start_scan)
        # 扫描在页面可见时才启动（on_shown），避免多个查看器页面同时扫描；
        # 隐藏时由 on_hidden 停止。

    def _setup_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(8)

        self.back_btn = QPushButton("← 返回")
        self.back_btn.setObjectName("BackBtn")
        self.back_btn.setToolTip("返回首页")
        self.back_btn.clicked.connect(self.back_requested.emit)
        layout.addWidget(self.back_btn)

        self.title_label = QLabel("")
        self.title_label.setObjectName("ViewerTitle")
        layout.addWidget(self.title_label)

        layout.addSpacing(8)

        sn_layout = QHBoxLayout()
        sn_layout.setSpacing(6)
        sn_layout.addWidget(QLabel("传感器"))
        self.sn_check_combo = CheckableComboBox()
        self.sn_check_combo.setMinimumWidth(240)
        self.sn_check_combo.checked_changed.connect(self._update_buttons)
        sn_layout.addWidget(self.sn_check_combo)
        layout.addLayout(sn_layout)

        self.refresh_btn = QPushButton("刷新")
        self.refresh_btn.setObjectName("GhostBtn")
        self.refresh_btn.clicked.connect(self._start_scan)
        layout.addWidget(self.refresh_btn)

        self.connect_btn = QPushButton("连接")
        self.connect_btn.setObjectName("PrimaryBtn")
        self.connect_btn.clicked.connect(self._on_connect)
        layout.addWidget(self.connect_btn)

        self.disconnect_btn = QPushButton("断开")
        self.disconnect_btn.setObjectName("DangerBtn")
        self.disconnect_btn.setEnabled(False)
        self.disconnect_btn.clicked.connect(self._on_disconnect)
        layout.addWidget(self.disconnect_btn)

        self.model_label = QLabel("型号 · --")
        layout.addWidget(self.model_label)

        layout.addSpacing(12)

        layout.addWidget(QLabel("Marker"))
        self.marker_spin = QSpinBox()
        self.marker_spin.setRange(1, 99)
        self.marker_spin.setValue(12)
        self.marker_spin.setToolTip("设为21以启用六维力估计")
        self.marker_spin.setFixedWidth(64)
        layout.addWidget(self.marker_spin)

        layout.addSpacing(12)

        self.calib_btn = QPushButton("校准")
        self.calib_btn.setObjectName("GhostBtn")
        self.calib_btn.setEnabled(False)
        self.calib_btn.clicked.connect(self.calibrate_request.emit)
        layout.addWidget(self.calib_btn)

        self.start_btn = QPushButton("开始")
        self.start_btn.setObjectName("PrimaryBtn")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._on_start)
        layout.addWidget(self.start_btn)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("DangerBtn")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop)
        layout.addWidget(self.stop_btn)

        layout.addStretch()

        self.weight_btn = QPushButton("权重目录")
        self.weight_btn.setObjectName("GhostBtn")
        self.weight_btn.setToolTip("选择自定义ONNX权重文件夹（按SN匹配）")
        self.weight_btn.clicked.connect(self._select_weight_dir)
        layout.addWidget(self.weight_btn)

        self.weight_label = QLabel("默认")
        self.weight_label.setObjectName("WeightStatus")
        self.weight_label.setStyleSheet("color: #64748b; font-size: 12px;")
        layout.addWidget(self.weight_label)

        layout.addSpacing(36)

        self.data_capture_btn = QPushButton("数据采集")
        self.data_capture_btn.setObjectName("GhostBtn")
        self.data_capture_btn.setToolTip("配置并开始录制传感器数据到本地文件")
        self.data_capture_btn.clicked.connect(self._on_data_capture)
        layout.addWidget(self.data_capture_btn)

        layout.addStretch()

    def _start_scan(self):
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        worker = DeviceScanWorker()
        worker.devices_found.connect(self._on_scan_result)
        worker.scan_error.connect(self._on_scan_error)
        worker.finished.connect(self._on_scan_finished)
        self._scan_worker = worker
        worker.start()

    def _on_scan_finished(self):
        # 等线程真正结束后再释放引用，避免 QThread 在 run() 未退出时被回收
        worker = self._scan_worker
        self._scan_worker = None
        if worker is not None:
            worker.deleteLater()

    def set_title(self, text):
        """设置查看器标题（紧跟返回按钮，弱化展示）。"""
        self.title_label.setText(text or "")

    def set_category(self, cat_id):
        """设置类别过滤：只显示属于该类别的传感器。

        cat_id 为 None 表示不过滤。设置后若已扫描过则立即重新过滤显示。
        """
        self._category = cat_id
        if self._last_raw_sns is not None:
            self._apply_devices(list(self._last_raw_sns))

    def _on_scan_result(self, sns):
        # 设备列表未变化时直接跳过，避免每 2 秒重建下拉框导致滚动位置被重置、
        # 勾选状态与展开状态被打断（下拉框"弹回顶部"）。
        raw = tuple(sorted(sns)) if sns else ()
        if self._last_raw_sns is not None and raw == self._last_raw_sns:
            self._update_buttons()
            return
        self._last_raw_sns = raw
        self._apply_devices(list(raw))

    def _apply_devices(self, raw_sns):
        """按当前类别过滤原始 SN，重建勾选下拉框，并通知采集面板。"""
        filtered = filter_sns_by_category(raw_sns, self._category)
        self.devices_scanned.emit(filtered)

        # 保存当前勾选的 SN，避免刷新时丢失用户选择
        previous = set(self.sn_check_combo.checked_items())
        self.sn_check_combo.clear_items()
        if filtered:
            self.sn_check_combo.add_select_all_item()
            for sn in filtered:
                self.sn_check_combo.add_item(sn, checked=(sn in previous))
            self._had_devices = True
        else:
            self.sn_check_combo.add_placeholder("未找到设备")
            if self._had_devices and self._connected and not self._streaming:
                self._on_disconnect()
            self._had_devices = False
        self._update_buttons()

    def _apply_category_filter(self):
        """对当前下拉框中的 SN 重新按类别过滤（用于切换类别 / UI 热更新后）。"""
        current = self.sn_check_combo.all_items()
        filtered = filter_sns_by_category(current, self._category)
        if filtered == current:
            self._update_buttons()
            return
        previous = set(self.sn_check_combo.checked_items())
        self.sn_check_combo.clear_items()
        if filtered:
            self.sn_check_combo.add_select_all_item()
            for sn in filtered:
                self.sn_check_combo.add_item(sn, checked=(sn in previous))
        else:
            self.sn_check_combo.add_placeholder("未找到设备")
        self.devices_scanned.emit(filtered)
        self._update_buttons()

    def _on_scan_error(self, msg):
        # 出错后强制下一次成功扫描重建列表，避免把"错误"占位误判为未变化
        self._last_raw_sns = None
        self.sn_check_combo.clear_items()
        self.sn_check_combo.add_placeholder("错误")
        self._update_buttons()

    def _on_connect(self):
        sns = self.sn_check_combo.checked_items()
        if not sns:
            QMessageBox.warning(
                self, "未选择传感器",
                "请先在下拉框中勾选至少一个传感器。"
            )
            return

        # 防呆：必须已选择权重目录
        if not self._weight_dir:
            QMessageBox.critical(
                self, "未选择权重目录",
                "请先点击【权重目录】按钮，选择包含传感器权重文件的目录后再连接。\n\n"
                "权重目录中应包含按传感器SN命名的子文件夹（如 S12345678/），"
                "每个子文件夹中存放对应的ONNX模型文件。"
            )
            return
        valid, err_msg = self._validate_weight_dir(self._weight_dir)
        if not valid:
            QMessageBox.critical(
                self, "权重目录无效",
                f"当前权重目录校验失败：{err_msg}\n\n"
                "请重新选择有效的权重目录后再连接。"
            )
            return

        configs = []
        finder = VTSDeviceFinder()
        for sn in sns:
            # 防呆：每个传感器都必须有对应的权重子文件夹
            if not self._find_sn_weight_folder(self._weight_dir, sn):
                QMessageBox.critical(
                    self, "未找到匹配的权重文件",
                    f"在权重目录中未找到与传感器SN({sn})匹配的子文件夹。\n\n"
                    f"请确认权重目录中存在名为\"{sn}\"或包含\"{sn}\"的子文件夹，"
                    "且其中包含ONNX模型文件。\n\n"
                    f"当前权重目录: {self._weight_dir}"
                )
                return
            config = finder.get_device_by_sn(sn)
            if config is None:
                QMessageBox.warning(
                    self, "连接错误",
                    f"无法获取设备信息，请确认传感器已连接 (SN: {sn})"
                )
                return
            configs.append(config)

        self.model_label.setText(f"型号: {len(configs)}个传感器")
        self.connect_request.emit(configs)
        self._connected = True
        self._streaming = True
        self._refresh_timer.stop()
        self._update_buttons()

    def _on_disconnect(self):
        self.disconnect_request.emit()
        self._connected = False
        self._streaming = False
        self.model_label.setText("型号: --")
        self.on_shown()
        self._update_buttons()

    def _on_start(self):
        # 顶部「开始」控制渲染流输出（与采集面板是否展开无关）
        self._streaming = True
        self.on_hidden()
        self._update_buttons()
        self.start_request.emit()

    def _on_stop(self):
        # 顶部「停止」停止渲染流输出；录制联动由宿主在 stop_request 槽里处理
        self._streaming = False
        self.on_shown()
        self._update_buttons()
        self.stop_request.emit()

    def on_worker_connected(self):
        self._connected = True
        self._update_buttons()

    def on_worker_disconnected(self):
        self._connected = False
        self._streaming = False
        self.on_shown()
        self._update_buttons()

    def on_shown(self):
        """页面可见时：未连接则启动设备扫描计时器。"""
        if not self._connected and self.isVisible():
            self._refresh_timer.start(2000)
            self._start_scan()

    def on_hidden(self):
        """页面隐藏时：停止设备扫描（避免多页同时扫描）。"""
        self._refresh_timer.stop()

    def reset_state(self):
        """重置为初始状态（未连接、无设备列表、无扫描缓存）。

        用于返回首页：下次进入查看器页时从零开始，重新扫描并重新勾选。
        """
        self._connected = False
        self._streaming = False
        self._had_devices = False
        self._capture_active = False
        self._last_raw_sns = None
        self._refresh_timer.stop()
        self.sn_check_combo.clear_items()
        self.sn_check_combo.add_placeholder("未找到设备")
        self.model_label.setText("型号 · --")
        self._update_buttons()

    def _update_buttons(self):
        has_selection = len(self.sn_check_combo.checked_items()) > 0
        self.connect_btn.setEnabled(has_selection and not self._connected)
        self.refresh_btn.setEnabled(not self._connected)
        self.sn_check_combo.setEnabled(not self._connected)
        self.marker_spin.setEnabled(not self._connected)
        self.weight_btn.setEnabled(not self._connected)
        self.data_capture_btn.setEnabled(True)

        # 顶部按钮只由渲染流状态 _streaming 单一驱动，与采集面板是否展开无关
        self.disconnect_btn.setEnabled(self._connected and not self._streaming)
        self.calib_btn.setEnabled(self._connected)
        self.start_btn.setEnabled(self._connected and not self._streaming)
        self.stop_btn.setEnabled(self._connected and self._streaming)

    def _restore_settings(self):
        try:
            if os.path.exists(SETTINGS_FILE):
                with open(SETTINGS_FILE, "r") as f:
                    data = json.load(f)
                wd = data.get("weight_dir", "")
                if wd and os.path.isdir(wd):
                    self._weight_dir = wd
                    name = os.path.basename(wd) or wd
                    self.weight_label.setText(name)
                    self.weight_label.setStyleSheet(
                        "color: #34d399; font-size: 12px; font-weight: 600;"
                    )
        except Exception:
            pass

    def _save_settings(self):
        try:
            data = {"weight_dir": self._weight_dir or ""}
            os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
            with open(SETTINGS_FILE, "w") as f:
                json.dump(data, f)
        except Exception:
            pass

    def _find_sn_weight_folder(self, weight_dir, sn):
        """在权重目录中查找匹配给定SN的子文件夹，返回文件夹路径或None."""
        if not weight_dir or not os.path.isdir(weight_dir) or not sn:
            return None
        sn_upper = sn.upper()
        for entry in os.listdir(weight_dir):
            entry_path = os.path.join(weight_dir, entry)
            if os.path.isdir(entry_path) and entry.upper() == sn_upper:
                return entry_path
        return None

    def _validate_weight_dir(self, d):
        """校验权重目录是否包含至少一个有效子文件夹（含模型文件且名称像合法SN）."""
        if not d or not os.path.isdir(d):
            return False, "目录不存在"
        has_valid = False
        for entry in os.listdir(d):
            entry_path = os.path.join(d, entry)
            if not os.path.isdir(entry_path):
                continue
            # 子文件夹必须含文件
            has_files = False
            for f in os.listdir(entry_path):
                if os.path.isfile(os.path.join(entry_path, f)):
                    has_files = True
                    break
            if not has_files:
                continue
            # 子文件夹名必须像合法SN（至少4位字母或数字组合）
            if len(entry) >= 4 and any(c.isdigit() for c in entry) and any(c.isalpha() for c in entry):
                has_valid = True
                break
        if not has_valid:
            return False, "所选目录中未找到任何符合命名规范的权重子文件夹\n（子文件夹名应为传感器SN，至少包含字母+数字，如 S12345678 或 GF515I）"
        return True, ""

    def _select_weight_dir(self):
        start = self._weight_dir if self._weight_dir else ""
        d = QFileDialog.getExistingDirectory(self, "选择自定义权重目录", start)
        if d:
            valid, err_msg = self._validate_weight_dir(d)
            if not valid:
                QMessageBox.critical(
                    self, "权重目录无效",
                    f"权重目录校验失败：{err_msg}\n\n"
                    "请选择一个包含按传感器SN命名的子文件夹的目录，"
                    "每个子文件夹中应包含对应的ONNX权重文件。"
                )
                return
            self._weight_dir = d
            name = os.path.basename(d) or d
            self.weight_label.setText(name)
            self.weight_label.setStyleSheet(
                "color: #34d399; font-size: 12px; font-weight: 600;"
            )
            self._save_settings()

    def get_weight_dir(self):
        return self._weight_dir

    def _on_data_capture(self):
        """点击后校验连接状态，再请求切换数据采集面板的显示/隐藏。"""
        if self._capture_active:
            # 已展开时始终允许收起，避免连接异常后无法退出面板
            self.data_capture_request.emit()
            return
        if not self._connected:
            QMessageBox.warning(
                self, "未连接设备",
                "请先选择传感器并点击【连接】按钮，连接设备后再打开数据采集配置面板。"
            )
            return
        self.data_capture_request.emit()

    def set_capture_active(self, active):
        """反映数据采集面板是否展开：切换按钮文案、高亮与顶部按钮可用态。"""
        self._capture_active = bool(active)
        if self._capture_active:
            self.data_capture_btn.setText("退出采集")
            self.data_capture_btn.setObjectName("DangerBtn")
        else:
            self.data_capture_btn.setText("数据采集")
            self.data_capture_btn.setObjectName("GhostBtn")
        self.data_capture_btn.style().unpolish(self.data_capture_btn)
        self.data_capture_btn.style().polish(self.data_capture_btn)
        self._update_buttons()

    def get_marker_size(self):
        return self.marker_spin.value()

    def get_marker_offsets(self):
        return [10, 10, 10, 10]

    def export_ui_state(self):
        """导出控件状态，供 UI 热更新后恢复。"""
        return {
            "connected": self._connected,
            "streaming": self._streaming,
            "had_devices": self._had_devices,
            "weight_dir": self._weight_dir,
            "marker_size": self.marker_spin.value(),
            "checked_sns": list(self.sn_check_combo.checked_items()),
            "all_sns": list(self.sn_check_combo.all_items()),
            "last_sns": self._last_raw_sns,
            "model_text": self.model_label.text(),
            "weight_text": self.weight_label.text(),
            "weight_style": self.weight_label.styleSheet(),
        }

    def apply_ui_state(self, state):
        """恢复 export_ui_state 导出的状态。"""
        if not state:
            return

        self._connected = bool(state.get("connected"))
        self._streaming = bool(state.get("streaming"))
        self._had_devices = bool(state.get("had_devices"))
        self._last_raw_sns = state.get("last_sns")
        self._weight_dir = state.get("weight_dir")

        marker = state.get("marker_size")
        if isinstance(marker, int):
            self.marker_spin.setValue(marker)

        self.model_label.setText(state.get("model_text") or "型号 · --")
        self.weight_label.setText(state.get("weight_text") or "默认")
        style = state.get("weight_style")
        if style:
            self.weight_label.setStyleSheet(style)

        all_sns = state.get("all_sns") or []
        checked = set(state.get("checked_sns") or [])
        self.sn_check_combo.clear_items()
        if all_sns:
            self.sn_check_combo.add_select_all_item()
            for sn in all_sns:
                self.sn_check_combo.add_item(sn, checked=(sn in checked))
        elif self._had_devices:
            self.sn_check_combo.add_placeholder("未找到设备")

        if self._category is not None:
            self._apply_category_filter()

        if self._connected:
            self._refresh_timer.stop()
        else:
            self.on_shown()

        self._update_buttons()

    def prepare_destroy(self):
        """销毁前停止定时扫描，避免回调打到已删除控件。"""
        self._refresh_timer.stop()
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._scan_worker.blockSignals(True)
