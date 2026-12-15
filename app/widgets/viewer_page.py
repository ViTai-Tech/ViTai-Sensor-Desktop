# coding=utf-8
"""按传感器类别划分的查看器页面。

每一个 ViewerPage 对应一个传感器类别（如「灵巧手」或「夹爪」），内部持有
自己的 DevicePanel（已按类别过滤设备列表）、MultiSensorViewer 与
CaptureConfigWidget，并独立管理该类别的采集 worker 与数据采集客户端。

这样多个类别可各自保持连接与采集状态，互不干扰，类似于 Web 端把
hand / gripper 拆成两个独立路由的查看器。主窗口 MainWindow 作为导航外壳，
负责在 Home 页与各 ViewerPage 之间切换。
"""

import json
import os
import time

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QSplitter,
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QLabel,
    QMessageBox,
    QTextEdit,
)

from app.sensor_worker import SensorWorker
from app.sensor_categories import get_category
from app.sdk import VTSDataType

from app.widgets.device_panel import DevicePanel, SETTINGS_FILE
from app.widgets.multi_sensor_viewer import MultiSensorViewer
from app.widgets.capture_config import CaptureConfigWidget


# --------------------------------------------------------------------------- #
# 预览帧率控制
#
# 逐帧在 GUI 线程做 OpenCV 着色 + QPixmap 平滑缩放 + 折线图重绘非常昂贵，
# 多路同时出流时事件队列会积压到按钮/输入框完全无响应。
#
# 帧率来源优先级：
#   1. settings.json 的 "preview_fps"（"auto"/"high"/"medium"/"low"/数字）
#   2. auto：按传感器路数 + 本机 CPU 核心数自适应（低配更激进降频）
#
# 采集读的是 SensorWorker.latest_data()，与预览推送解耦，降频不影响落盘完整性。
# --------------------------------------------------------------------------- #
PREVIEW_FPS_PRESETS = {"high": 30, "medium": 20, "low": 12}
PREVIEW_FPS_DEFAULT = 30       # auto / 高配、低路数
PREVIEW_FPS_MIN = 5
PREVIEW_FPS_MAX = 60
PREVIEW_FEW_THRESHOLD = 4      # auto 模式下超过该路数降频
PREVIEW_FPS_CROWDED = 12
LOW_CPU_CORES = 4              # CPU 逻辑核心数 <= 此值视为低配
PREVIEW_FPS_LOW_CPU_MIN = 8    # 低配且多路时的兜底帧率

# --------------------------------------------------------------------------- #
# 重推理帧率控制（marker_img / diff_img / depth / 力等计算型数据）
#
# 重推理帧率直接决定「计算型视频」里唯一帧的数量：采集主循环按轻量帧率(~80fps)
# 写 mp4，而 marker 等只有重推理帧才更新；8fps 重推理 → 每帧重复约 10 次，视频
# 明显卡顿。按传感器路数自适应：单路尽量拉高，多路保守，避免抢占采集线程。
# 目标值只是上限，SensorWorker 会按实测推理耗时把间隔限制在「耗时」附近，
# 因此即使设很高也不会真的每帧都跑满重推理。另可用 settings.json 的
# "heavy_fps" 覆盖（数字 / "auto" / "high" / "medium" / "low"）。
# --------------------------------------------------------------------------- #
HEAVY_FPS_AUTO = 60            # 单路 / 高配默认（目标上限；实际受推理耗时约束）
HEAVY_FPS_BY_SENSOR = {2: 20, 3: 14}   # 2/3 路折中，>=4 路沿用低档
HEAVY_FPS_CROWDED = 8
HEAVY_FPS_MIN = 5
HEAVY_FPS_MAX = 60


def _load_setting(name, default="auto"):
    """读取 settings.json 的单个配置项，异常时回退 default。"""
    try:
        if os.path.exists(SETTINGS_FILE):
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            v = data.get(name, default)
            return v if isinstance(v, (str, int, float)) else default
    except Exception:
        pass
    return default


def _resolve_heavy_fps(n_sensors):
    """根据配置 + 路数计算重推理目标帧率。"""
    cfg = _load_setting("heavy_fps")
    if isinstance(cfg, (int, float)) and not isinstance(cfg, bool):
        return max(HEAVY_FPS_MIN, min(HEAVY_FPS_MAX, int(cfg)))
    key = str(cfg).strip().lower()
    if key == "high":
        return HEAVY_FPS_MAX
    if key == "medium":
        return 16
    if key == "low":
        return HEAVY_FPS_CROWDED
    # auto：按路数降档；SensorWorker 还会按实测推理耗时二次放宽
    return HEAVY_FPS_BY_SENSOR.get(n_sensors, HEAVY_FPS_CROWDED
                                   if n_sensors >= 4 else HEAVY_FPS_AUTO)


def _load_preview_fps_setting():
    """读取 settings.json 的 preview_fps 配置，异常时回退 'auto'。"""
    return _load_setting("preview_fps")


def _resolve_preview_fps(n_sensors):
    """根据配置 + 路数 + CPU 能力计算实际预览帧率。"""
    cfg = _load_preview_fps_setting()
    # 显式数字：直接作为帧率（夹在合理范围）
    if isinstance(cfg, (int, float)) and not isinstance(cfg, bool):
        return max(PREVIEW_FPS_MIN, min(PREVIEW_FPS_MAX, int(cfg)))
    key = str(cfg).strip().lower()
    if key in PREVIEW_FPS_PRESETS:
        return PREVIEW_FPS_PRESETS[key]
    if key != "auto":
        # 非法配置按 auto 处理
        key = "auto"

    # auto：低配机器更保守，路数更多时进一步降频
    cores = os.cpu_count() or LOW_CPU_CORES + 1
    low_cpu = cores <= LOW_CPU_CORES
    threshold = max(2, PREVIEW_FEW_THRESHOLD - 1) if low_cpu else PREVIEW_FEW_THRESHOLD
    if n_sensors < threshold:
        return PREVIEW_FPS_DEFAULT
    if low_cpu and n_sensors >= threshold + 1:
        return PREVIEW_FPS_LOW_CPU_MIN
    return PREVIEW_FPS_CROWDED


class ViewerPage(QWidget):
    back_requested = pyqtSignal()
    status_changed = pyqtSignal(str)
    timestamp_changed = pyqtSignal(str)
    transient_message = pyqtSignal(str, int)

    def __init__(self, cat_id, parent=None):
        super().__init__(parent)
        self.setObjectName("ViewerPage")
        self.category = cat_id

        self._workers = {}   # sn -> SensorWorker
        self._configs = []   # 已连接的传感器配置
        self._fps = {}       # sn -> 最近帧率
        self._last_preview_ts = {}  # sn -> 上次刷新预览的单调时间（显示节流）
        self._preview_fps = PREVIEW_FPS_DEFAULT  # 当前实际预览帧率
        # 停止超时、仍在自行退出的 worker（sn -> SensorWorker）。卡在 SDK 打开/
        # 标定里的线程不能强杀，只能等它自然退出后再回收。
        self._orphan_workers = {}
        self._pending_sns = set()  # 孤儿 worker 的 SN：相机可能仍被占用
        self._capture_layout_done = False  # splitter 初始尺寸是否已设置

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.device_panel = DevicePanel()
        self.device_panel.set_category(self.category)
        cat = get_category(self.category)
        self.device_panel.set_title(cat["title"] if cat else "")
        root.addWidget(self.device_panel)

        # body 区用横向 QSplitter：左=查看器（弹性），右=采集配置
        self.body_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.body_splitter.setContentsMargins(0, 0, 0, 0)
        self.body_splitter.setHandleWidth(6)
        self.body_splitter.setChildrenCollapsible(False)
        self.body_splitter.setStretchFactor(0, 1)  # 查看器弹性占满
        self.body_splitter.setStretchFactor(1, 0)  # 配置项保持自身宽度
        root.addWidget(self.body_splitter, 1)

        self.multi_viewer = MultiSensorViewer()
        self.body_splitter.addWidget(self.multi_viewer)

        self.capture_panel = CaptureConfigWidget()
        # 出流校验以渲染线程为准：把当前 SensorWorker 的出流 SN 注入采集面板
        self.capture_panel.set_rendering_sns_provider(self._rendering_sns)
        # 逐路出流状态：供「开始保存」前校验已连接传感器是否全部连接成功
        self.capture_panel.set_sensor_streaming_provider(
            self._sensor_streaming_status)
        # 采集复用渲染线程已打开的设备（同一台相机不能并发打开）
        self.capture_panel.set_sensor_workers_provider(
            self._sensor_workers_for_capture)
        # 采集面板常驻显示，不受按钮控制
        self.body_splitter.addWidget(self.capture_panel)

    # ------------------------------------------------------------------ #
    # 数据采集面板布局（面板常驻显示，不受按钮控制）
    # ------------------------------------------------------------------ #
    def _layout_capture(self):
        """设置查看器 / 采集面板的宽度，采集面板固定为最小宽度。"""
        from app.widgets.capture_config import CAPTURE_PANEL_WIDTH

        total = self.body_splitter.width()
        if total <= 0:
            total = self.width()
        cfg_w = CAPTURE_PANEL_WIDTH
        viewer_w = max(360, total - cfg_w)
        self.body_splitter.setSizes([viewer_w, cfg_w])

    def is_capturing(self):
        """数据采集是否正在进行。"""
        panel = getattr(self, "capture_panel", None)
        return panel is not None and panel.is_running()

    def keyPressEvent(self, event):
        """q / Esc 停止采集（等同配置面板的「停止采集」按钮）。

        只在本页确实有采集任务时拦截，且不抢占输入框/下拉框的按键。
        """
        if event.key() in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            focused = QApplication.focusWidget()
            text_inputs = (QLineEdit, QTextEdit, QPlainTextEdit,
                           QComboBox, QAbstractSpinBox)
            if not isinstance(focused, text_inputs):
                panel = getattr(self, "capture_panel", None)
                if panel is not None and panel.is_running():
                    panel.stop_capture()
                    event.accept()
                    return
        super().keyPressEvent(event)

    def confirm_leave_capture(self):
        """有正在录制的 episode 时询问是否保存。

        返回首页前调用；返回 True 表示可以继续，False 表示用户取消。
        """
        if not self.is_capturing():
            return True

        if self.capture_panel.has_active_episode():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("保存录制")
            box.setText(
                "当前正在录制 episode，返回首页将停止采集。\n"
                "是否保存正在录制的 episode？"
            )
            save_btn = box.addButton(
                "保存并退出", QMessageBox.ButtonRole.YesRole)
            discard_btn = box.addButton(
                "丢弃并退出", QMessageBox.ButtonRole.NoRole)
            box.setDefaultButton(save_btn)
            box.exec()
            if box.clickedButton() is discard_btn:
                self.capture_panel.discard_recording()
        return True

    # ------------------------------------------------------------------ #
    # 信号连接
    # ------------------------------------------------------------------ #
    def _connect_signals(self):
        self.device_panel.connect_request.connect(self._on_connect)
        self.device_panel.disconnect_request.connect(self._on_disconnect)
        self.device_panel.start_request.connect(self._on_start)
        self.device_panel.stop_request.connect(self._on_stop)
        self.device_panel.calibrate_request.connect(self._on_calibrate)
        self.device_panel.devices_scanned.connect(self.capture_panel.set_devices)
        self.device_panel.back_requested.connect(self.back_requested.emit)
        # self.device_panel.preview_fps_changed.connect(self._on_preview_fps_changed)  # 档位选项暂注释

    # ------------------------------------------------------------------ #
    # worker 管理
    # ------------------------------------------------------------------ #
    def _sns(self):
        return [c.SN for c in self._configs]

    def _rendering_sns(self):
        """渲染线程（SensorWorker）当前正在出流的 SN 列表。"""
        return [sn for sn, worker in self._workers.items() if worker.isRunning()]

    def _sensor_streaming_status(self):
        """已连接传感器的出流状态：{sn: 是否连接成功且近期有数据}。

        以用户点「连接」时的配置为准：worker 尚未打开/标定完成、已报错退出
        或近期无新帧的 SN 都会记为 False，即使 isRunning() 仍为 True。
        """
        status = {}
        for config in self._configs:
            sn = config.SN
            worker = self._workers.get(sn)
            status[sn] = bool(worker is not None and worker.has_streaming_data())
        return status

    def streaming_sns(self):
        """对外暴露正在出流（独占相机）的 SN 列表，供首页设备计数兜底。"""
        sns = self._rendering_sns()
        # 还在自行退出的孤儿 worker：相机可能尚未释放，扫描不到，也计入
        for sn in self._pending_sns:
            if sn not in sns:
                sns.append(sn)
        return sns

    def _sensor_workers_for_capture(self):
        """返回渲染线程 worker 表，供采集线程复用同一台设备（不再二次开相机）。"""
        return dict(self._workers)

    def _on_connect(self, configs):
        self._configs = list(configs)
        self._start_all_workers()

    def _start_all_workers(self):
        self._stop_all_workers()

        sns = self._sns()

        self.multi_viewer.set_sensors(sns)
        self.multi_viewer.set_loading(sns, True)

        self._fps.clear()
        self._last_preview_ts.clear()  # 重启出流后首帧立即显示，清掉 loading
        self._preview_fps = _resolve_preview_fps(len(sns))
        self._heavy_fps = _resolve_heavy_fps(len(sns))

        marker_size = self.device_panel.get_marker_size()
        offsets = self.device_panel.get_marker_offsets()
        weight_dir = self.device_panel.get_weight_dir()

        for config in self._configs:
            sn = config.SN
            worker = SensorWorker(
                config,
                marker_size,
                offsets,
                weight_dir,
                display_freq=self._preview_fps,
                heavy_freq=self._heavy_fps,
            )
            worker.data_ready.connect(
                lambda data, sn=sn: self._on_data_ready(sn, data)
            )
            worker.error_occurred.connect(
                lambda msg, sug, sn=sn: self._on_worker_error(sn, msg, sug)
            )
            worker.fps_updated.connect(
                lambda fps, sn=sn: self._on_fps_updated(sn, fps)
            )
            worker.no_signal.connect(
                lambda sn=sn: self._on_no_signal(sn)
            )
            worker.calibrated.connect(
                lambda sn=sn: self.multi_viewer.invalidate_overlay_mask(sn)
            )
            worker.weight_status.connect(self._on_weight_status)
            self._workers[sn] = worker
            worker.start()

        self.capture_panel.set_rendering_streaming(bool(self._rendering_sns()))
        self.set_status(f"采集中 ({len(self._configs)}个传感器)")

    def _on_disconnect(self):
        self._stop_all_workers()
        self._configs = []
        self._fps.clear()
        self.set_status("就绪")
        self.set_timestamp("时间戳: --")
        self.multi_viewer.reset()

    def _on_start(self):
        if not self._configs:
            return
        self._start_all_workers()

    def _on_stop(self):
        # 顶部「停止」：先结束正在录制的 episode（等同「停止保存」并等待写盘
        # 排空），再关闭采集线程，最后执行原有停流逻辑。
        # 采集线程必须一起关闭：它在启动时持有当时渲染 SensorWorker 的快照，
        # 若留着它只停渲染，下一次「开始」会创建新 worker，而采集线程仍在读
        # 旧 worker 的缓存帧，导致新 episode 只有目录/表头、没有实际数据。
        panel = getattr(self, "capture_panel", None)
        episode_saved = False
        if panel is not None:
            episode_saved = panel.stop_active_episode()
            panel.shutdown()
        self._stop_all_workers()
        self._fps.clear()
        self.set_status("已停止")
        self.set_timestamp("时间戳: --")
        if episode_saved:
            self.transient_message.emit("录制数据已落盘保存", 3000)

    def _on_calibrate(self):
        for worker in self._workers.values():
            if worker.isRunning():
                worker.calibrate()
        self.transient_message.emit("已重新校准", 2000)

    # 档位选项暂注释，默认自动（档位变更处理方法一并禁用）
    # def _on_preview_fps_changed(self):
    #     old = self._preview_fps
    #     self._preview_fps = _resolve_preview_fps(len(self._configs))
    #     self._last_preview_ts.clear()
    #     msg = f"预览帧率: {self._preview_fps}fps"
    #     if self._rendering_sns() and self._preview_fps > old:
    #         msg += "（提高推送频率需重新连接）"
    #     self.transient_message.emit(msg, 3000)

    def _on_data_ready(self, sn, data):
        # 每路独立节流：丢弃超出 _preview_fps 的显示帧，给 GUI 线程留出
        # 处理按钮/输入事件的余量。采集读 latest_data()，不依赖此回调，
        # 因此这里丢帧不会造成落盘数据缺失。
        now = time.monotonic()
        if now - self._last_preview_ts.get(sn, 0.0) < 1.0 / self._preview_fps:
            return
        self._last_preview_ts[sn] = now

        self.multi_viewer.set_loading([sn], False)
        self.multi_viewer.update_data(sn, data)
        if VTSDataType.TIME_STAMP in data:
            self.set_timestamp(f"时间戳: {data[VTSDataType.TIME_STAMP]}")

    def _on_weight_status(self, applied, msg):
        self.transient_message.emit(msg, 3000)

    def _on_fps_updated(self, sn, fps):
        self._fps[sn] = fps
        self.multi_viewer.set_fps(sn, fps)

    def _on_no_signal(self, sn):
        """某路无新帧：只把这一行置为“无信号”，其余传感器照常显示/保存。"""
        self._fps.pop(sn, None)
        self.multi_viewer.set_no_signal(sn)
        self.capture_panel.mark_sensor_no_signal(sn)

    def _on_worker_error(self, sn, message, suggestion):
        self._remove_worker(sn)
        self.capture_panel.set_rendering_streaming(bool(self._rendering_sns()))
        self.multi_viewer.remove_sensor(sn)
        if self._workers:
            self.transient_message.emit(f"[{sn}] {message}", 5000)
        else:
            full = message
            if suggestion:
                full += f"\n\n建议: {suggestion}"
            QMessageBox.critical(self, f"传感器错误 ({sn})", full)
            self.set_status(f"错误: {message[:60]}")
            self.device_panel.on_worker_disconnected()

    def _remove_worker(self, sn, timeout_ms=2000):
        """停止并移除某个传感器 worker。

        注意：不能用 terminate()。灵巧手有多个传感器，线程可能正卡在 SDK 的
        打开/标定或取帧调用里，terminate 会让 QThread 收不到 finished，
        随后的 wait() 就变成永久阻塞，界面表现为「点了没反应」。
        这里的做法是：超时后断开信号、转入孤儿列表，由定时器轮询等它自然退出。
        """
        worker = self._workers.pop(sn, None)
        if worker is None:
            return

        worker.stop()
        if not worker.isRunning() or worker.wait(timeout_ms):
            worker.deleteLater()
            return

        # 还在 SDK 调用里：断开信号（避免回调打到已重置的视图），延后回收
        worker.blockSignals(True)
        self._orphan_workers[sn] = worker
        self._pending_sns.add(sn)
        QTimer.singleShot(500, self._reap_orphan_workers)

    def _reap_orphan_workers(self):
        """轮询回收此前停止超时的 worker（线程退出后才能安全销毁）。"""
        for sn, worker in list(self._orphan_workers.items()):
            if worker.isRunning():
                continue
            worker.deleteLater()
            self._orphan_workers.pop(sn, None)
            self._pending_sns.discard(sn)
        if self._orphan_workers:
            QTimer.singleShot(1000, self._reap_orphan_workers)

    def _stop_all_workers(self):
        workers = dict(self._workers)
        self._workers.clear()

        # 先对全部 worker 发出停止信号，让它们并行收尾
        for worker in workers.values():
            worker.stop()

        # 共用同一个等待窗口（而不是逐个 wait 超时后累加）：
        # 灵巧手有多台传感器，串行等待会让返回首页卡上十几秒
        deadline = time.monotonic() + 2.0
        for worker in workers.values():
            if worker.isRunning():
                worker.wait(max(0, int((deadline - time.monotonic()) * 1000)))

        for sn, worker in workers.items():
            if worker.isRunning():
                # 仍卡在 SDK 调用里：断开信号，转入孤儿列表等它自己退出
                worker.blockSignals(True)
                self._orphan_workers[sn] = worker
                self._pending_sns.add(sn)
            else:
                worker.deleteLater()
        if self._orphan_workers:
            QTimer.singleShot(500, self._reap_orphan_workers)

        panel = getattr(self, "capture_panel", None)
        if panel is not None:
            panel.set_rendering_streaming(False)

    def release_devices(self):
        """返回首页时调用：断开连接、停采集与出流并释放相机。

        返回首页后不保留采集状态：设备列表清空、查看器画面清空，
        下次进入该类别页面即全新开始（重新扫描 + 重新勾选 + 重新连接）。
        采集面板保持常驻显示，仅停止其中的采集任务。
        同时释放相机，保证首页能真实扫描到设备（SDK 枚举不到被占用的设备）。

        注意：采集进行中时的确认询问由 confirm_leave_capture() 负责，
        调用方（返回首页）需先调用它，用户取消则不应再调用本方法。
        """
        # 采集线程复用出流线程的帧数据，必须先停采集再停出流
        panel = getattr(self, "capture_panel", None)
        if panel is not None:
            try:
                panel.shutdown()
            except Exception:
                pass
            try:
                panel.set_devices([])
            except Exception:
                pass

        # 停出流 + 清空连接配置 + 重置查看器画面
        self._on_disconnect()
        # 设备面板回到初始状态（清空下拉框与扫描缓存）
        self.device_panel.reset_state()

    def set_status(self, text):
        self.status_changed.emit(text)

    def set_timestamp(self, text):
        self.timestamp_changed.emit(text)

    def shutdown(self):
        """关闭时调用：停采集客户端与全部 worker。"""
        try:
            if getattr(self, "capture_panel", None) is not None:
                self.capture_panel.shutdown()
        except Exception:
            pass
        self._stop_all_workers()
        # 退出前给孤儿线程一点收尾时间，尽量避免 QThread 在运行中被析构
        for sn, worker in list(self._orphan_workers.items()):
            if worker.wait(1000):
                worker.deleteLater()
                self._orphan_workers.pop(sn, None)
                self._pending_sns.discard(sn)

    # ------------------------------------------------------------------ #
    # 可见性：页面隐藏时停止设备扫描（避免多页同时扫描），显示时恢复
    # ------------------------------------------------------------------ #
    def on_shown(self):
        """页面可见时刷新设备列表（主窗口切页后调用）。"""
        self.device_panel.on_shown()

    def showEvent(self, ev):
        super().showEvent(ev)
        self.device_panel.on_shown()
        if not self._capture_layout_done:
            self._capture_layout_done = True
            self._layout_capture()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        self.device_panel.on_hidden()
