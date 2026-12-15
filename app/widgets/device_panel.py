import os
import json
import gc
import time

from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    # QComboBox,  # 预览档位选项暂注释
    QLabel,
    QGroupBox,
    QSpinBox,
    QGridLayout,
    QMessageBox,
    QFileDialog,
)
from PyQt6.QtCore import pyqtSignal, QTimer, QThread
from app.sdk import VTSDeviceFinder, VTSError

from app.widgets.checkable_combo import CheckableComboBox
from app.sensor_categories import filter_sns_by_category
from app import camera_params

# duvc-ctl：Windows DirectShow UVC 相机控制库（用于读取相机参数 / 自动曝光）
try:
    import duvc_ctl as _duvc
except Exception as _duvc_import_exc:  # 未安装或平台不支持时，窗口仍可正常打开
    _duvc = None
    _DUVC_IMPORT_ERROR = str(_duvc_import_exc)
else:
    _DUVC_IMPORT_ERROR = ""

# V4L2：Linux 下的相机参数读取（Windows 走上面的 duvc-ctl）
try:
    from app import v4l2_probe as _v4l2
except Exception:  # 导入失败时退化为不读取参数，窗口仍可正常打开
    _v4l2 = None


def _normalize_duvc_path(path):
    """duvc 路径去掉 DirectShow 的 #{GUID}\\global 后缀，与 SDK 的 device_path 对齐。"""
    if not path:
        return ""
    return path.split("#{", 1)[0].rstrip("#\\/")


class DeviceScanWorker(QThread):
    """VTS SDK 传感器 SN 扫描（首页 HomePage 复用，保持原有返回类型）。"""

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
    back_requested = pyqtSignal()  # 请求返回首页
    devices_scanned = pyqtSignal(list)  # 扫描到的 SN 列表（供采集配置复用，免去重复检测）
    # preview_fps_changed = pyqtSignal()  # 预览档位变更（档位选项暂注释，默认自动）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DevicePanel")
        self.setFixedHeight(64)
        self._connected = False
        self._streaming = False
        self._had_devices = False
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
        self.calib_btn.clicked.connect(self._on_calibrate)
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

        layout.addStretch()

        # 预览帧率档位选项暂不展示，默认走自动（按路数/CPU 决定）：
        # layout.addWidget(QLabel("预览"))
        # self.fps_combo = QComboBox()
        # self.fps_combo.addItem("自动", "auto")
        # self.fps_combo.addItem("高 30", "high")
        # self.fps_combo.addItem("中 20", "medium")
        # self.fps_combo.addItem("低 12", "low")
        # self.fps_combo.setFixedWidth(78)
        # self.fps_combo.setToolTip("预览刷新帧率；多路传感器卡顿时可手动降频")
        # self.fps_combo.currentIndexChanged.connect(self._on_preview_fps_changed)
        # layout.addWidget(self.fps_combo)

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

    @staticmethod
    def _build_sdk_sn_by_path():
        """用 SDK 的 device_path 建立 设备路径 -> SN 映射。

        Windows:  \\\\?\\usb#vid_...&mi_00#8&xxxxxxxx&0&0000
                  duvc 路径在此基础上多出 DirectShow 的 #{GUID}\\global 后缀，
                  两者前缀一致，去掉后缀即可对齐。
        Linux:    /dev/videoN（或 /dev/v4l/by-path/...），V4L2 直接按节点读取。
        """
        mapping = {}
        try:
            finder = VTSDeviceFinder()
            for config in finder.get_devices():
                sn = getattr(config, "SN", "") or ""
                path = getattr(config, "device_path", "") or ""
                if not path and _sys.platform.startswith("linux"):
                    # Linux SDK 的 VTSDeviceConfig 只有 index，没有 device_path；
                    # index 即相机图像节点号 /dev/videoN（metadata 节点为 N+1）。
                    index = getattr(config, "index", None)
                    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
                        path = f"/dev/video{index}"
                if path and sn:
                    mapping[path.lower()] = sn
        except Exception:
            pass
        return mapping

    @classmethod
    def _build_sdk_path_by_sn(cls):
        """SN -> device_path 映射（Linux 下交给 V4L2 读取用）。"""
        return {
            sn: path for path, sn in cls._build_sdk_sn_by_path().items()
        }

    def _duvc_device_by_sn(self):
        """建立 SDK SN -> duvc Device 的映射（供连接前读取 AE 使用）。"""
        mapping = {}
        if _duvc is None:
            return mapping
        try:
            sn_by_path = self._build_sdk_sn_by_path()
            for dev in _duvc.list_devices():
                path = _normalize_duvc_path(getattr(dev, "path", "")).lower()
                sn = sn_by_path.get(path)
                if sn:
                    mapping[sn] = dev
        except Exception:
            pass
        return mapping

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

    def _on_scan_error(self, msg):
        # 出错后强制下一次成功扫描重建列表，避免把"错误"占位误判为未变化
        self._last_raw_sns = None
        self.sn_check_combo.clear_items()
        self.sn_check_combo.add_placeholder("错误")
        self._update_buttons()

    def _probe_camera_params(self, sns):
        """连接前读取各 SN 的相机参数，按平台分派到对应实现。

        两种实现都必须在 SDK 占用相机之前执行：Windows 用 duvc-ctl 打开
        DirectShow 相机，Linux 用 V4L2 ioctl 打开设备节点。参数按 SN 保存到
        app.camera_params，供放大窗口右侧面板展示，不在顶部 header 显示。
        """
        if not sns:
            return
        if _duvc is not None:
            self._probe_duvc_params(sns)
        elif _v4l2 is not None:
            self._probe_v4l2_params(sns)

    def _probe_duvc_params(self, sns):
        """Windows：用 duvc-ctl 读取各 SN 的相机参数，读完立即释放相机。

        每个相机读完即 close()，最后留出一点时间给 DirectShow 释放筛选图，
        再交回原逻辑用 VTSensor 打开。
        """
        prop_pairs = (
            ("brightness", _duvc.VidProp.Brightness),
            ("contrast", _duvc.VidProp.Contrast),
            ("hue", _duvc.VidProp.Hue),
            ("saturation", _duvc.VidProp.Saturation),
            ("sharpness", _duvc.VidProp.Sharpness),
            ("gamma", _duvc.VidProp.Gamma),
            ("white_balance", _duvc.VidProp.WhiteBalance),
            ("backlight", _duvc.VidProp.BacklightCompensation),
            ("gain", _duvc.VidProp.Gain),
        )
        device_by_sn = self._duvc_device_by_sn()
        for sn in sns:
            dev = device_by_sn.get(sn)
            if dev is None:
                camera_params.save(sn, {
                    "auto_exposure": "未找到相机",
                    "auto_white_balance": "未找到相机",
                    "power_line_frequency": "未找到相机",
                })
                continue
            params = {}
            cam = None
            try:
                cam = _duvc.CameraController(device=dev)
                for key, prop in prop_pairs:
                    result = cam.core.get(prop)
                    params[key] = (
                        result.value().value if result.is_ok() else "--"
                    )
                exposure = cam.core.get(_duvc.CamProp.Exposure)
                if exposure.is_ok():
                    setting = exposure.value()
                    params["exposure"] = setting.value
                    mode = str(_duvc.to_string(setting.mode)).upper()
                    state = {"AUTO": "开启", "MANUAL": "关闭"}.get(
                        mode, f"未知({mode})"
                    )
                else:
                    params["exposure"] = "--"
                    state = "读取失败"
                params["auto_exposure"] = state

                wb = cam.core.get(_duvc.VidProp.WhiteBalance)
                if wb.is_ok():
                    wb_mode = str(_duvc.to_string(wb.value().mode)).upper()
                    params["auto_white_balance"] = {
                        "AUTO": "开启", "MANUAL": "关闭"
                    }.get(wb_mode, f"未知({wb_mode})")
                else:
                    params["auto_white_balance"] = "读取失败"

                plf = cam.core.get(_duvc.VidProp.PowerLineFrequency)
                if plf.is_ok():
                    params["power_line_frequency"] = {
                        1: "50Hz", 2: "60Hz"
                    }.get(plf.value().value, "关闭")
                else:
                    params["power_line_frequency"] = "读取失败"
            except Exception:
                for key in ("auto_exposure", "auto_white_balance",
                            "power_line_frequency"):
                    params.setdefault(key, "读取异常")
            finally:
                camera_params.save(sn, params)
                if cam is not None:
                    try:
                        cam.close()
                    except Exception:
                        pass
                    del cam
        gc.collect()
        time.sleep(0.05)

    def _probe_v4l2_params(self, sns):
        """Linux：按 SDK 给出的设备节点（/dev/videoN）读取 V4L2 相机参数。

        每次读取单独打开并立即关闭设备节点，不留句柄；同样要在 SDK
        打开相机之前执行。
        """
        path_by_sn = self._build_sdk_path_by_sn()
        for sn in sns:
            path = path_by_sn.get(sn, "")
            params = _v4l2.read_params(path) if path else None
            if params is None:
                reason = "读取失败" if path else "未找到相机"
                camera_params.save(sn, {
                    "auto_exposure": reason,
                    "auto_white_balance": reason,
                    "power_line_frequency": reason,
                })
            else:
                camera_params.save(sn, params)

    def _on_connect(self):
        sns = self.sn_check_combo.checked_items()
        if not sns:
            QMessageBox.warning(
                self, "未选择传感器",
                "请先在下拉框中勾选至少一个传感器。"
            )
            return

        # 连接前先读相机参数并按 SN 保存（此时相机尚未被 SDK 占用），读完即关闭
        self._probe_camera_params(sns)

        configs = []
        finder = VTSDeviceFinder()
        for sn in sns:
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

    def _on_calibrate(self):
        # 校准前显式提醒：传感器被按压会导致校准结果错误
        QMessageBox.information(
            self, "校准提示",
            "请确保当前传感器未被按压"
        )
        self.calibrate_request.emit()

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

        # 顶部按钮只由渲染流状态 _streaming 单一驱动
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
                # 预览帧率档位恢复（档位选项暂注释，默认自动）
                # fps = str(data.get("preview_fps", "auto")).lower()
                # idx = self.fps_combo.findData(fps)
                # self.fps_combo.blockSignals(True)
                # self.fps_combo.setCurrentIndex(idx if idx >= 0 else 0)
                # self.fps_combo.blockSignals(False)
        except Exception:
            pass

    def _save_settings(self):
        try:
            # 保留已有字段（避免覆盖其它页面/组件写入的设置）
            data = {}
            if os.path.exists(SETTINGS_FILE):
                with open(SETTINGS_FILE, "r") as f:
                    data = json.load(f)
            data["weight_dir"] = self._weight_dir or ""
            # data["preview_fps"] = self.fps_combo.currentData() or "auto"
            os.makedirs(os.path.dirname(SETTINGS_FILE), exist_ok=True)
            with open(SETTINGS_FILE, "w") as f:
                json.dump(data, f)
        except Exception:
            pass

    # 档位选项暂注释，默认自动（档位切换相关方法一并禁用）
    # def _on_preview_fps_changed(self):
    #     """用户切换帧率档位：持久化并通知宿主。"""
    #     self._save_settings()
    #     self.preview_fps_changed.emit()
    #
    # def get_preview_fps_setting(self):
    #     return self.fps_combo.currentData() or "auto"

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
            self._weight_dir = d
            name = os.path.basename(d) or d
            self.weight_label.setText(name)
            self.weight_label.setStyleSheet(
                "color: #34d399; font-size: 12px; font-weight: 600;"
            )
            self._save_settings()

    def get_weight_dir(self):
        return self._weight_dir

    def get_marker_size(self):
        return self.marker_spin.value()

    def get_marker_offsets(self):
        return [10, 10, 10, 10]
