import os
import threading
import time

from PyQt6.QtCore import QThread, pyqtSignal
from app.sdk import VTSensor, VTSensorType, VTSDataType, VTSError

from app.sdk import FrameNotAvailableError


# 串行打开锁：多个 ViTai 传感器共享 USB2.0 带宽，必须「逐个」打开+标定，
# 不能 N 个线程同时开（前面已开、正在传图的传感器会抢带宽，导致后面标定极慢/失败）。
_OPEN_LOCK = threading.Lock()

# SDK 的 VTS-5004：取不到新帧（传感器拔掉 / 采集线程被长时间抢占）。
_NO_FRAME_ERROR_CODE = 5004

# 超过该时间未收到新帧即视为未出流（开始保存前的连接校验用）。
_STREAM_STALE_SEC = 2.0


def _is_no_frame_error(exc):
    """识别 “No new frame within ...” (VTS-5004) 错误，兼容两种 SDK 的错误字段。"""
    if getattr(exc, "error_code", None) == _NO_FRAME_ERROR_CODE:
        return True
    if FrameNotAvailableError is not None and isinstance(exc, FrameNotAvailableError):
        return True
    text = str(exc)
    return "VTS-5004" in text or "No new frame within" in text


# 轻量数据：每帧都采，仅从视频流取帧，不含任何推理，CPU 开销可忽略。
_LIGHT_DATA_TYPES = (
    VTSDataType.TIME_STAMP,
    VTSDataType.RAW_IMG,
    VTSDataType.WARPED_IMG,
)

# 重量数据：深度重建(ONNX+泊松DST) + marker 光流跟踪 + 六维力估计(MLP)。
# 这些是主要 CPU 开销来源。多个传感器并发做这些重推理时，会占满 CPU，
# 导致 MSMF 采集线程饿死（在 Windows 上表现为：只有先启动的那个传感器还能出帧，
# 其余传感器「无信号」、折线图不动）。SDK 的 collect_sensor_data 本身是线程安全的
# （每传感器各自持有独立的 ONNX session / 光流跟踪器），问题在 CPU 抢占而非共享状态。
#
# 因此：重量数据按独立频率限速（heavy_freq），轻量数据仍按显示频率全速更新，
# 既保留「并行显示」，又把总 CPU 压低到 Windows 能扛住的水平。
_HEAVY_DATA_TYPES = (
    VTSDataType.DIFF_IMG,
    VTSDataType.DEPTH_MAP,
    VTSDataType.MARKER_IMG,
    VTSDataType.MARKER_ORIGIN_VECTOR,
    VTSDataType.MARKER_CURRENT_VECTOR,
    VTSDataType.MARKER_OFFSET_VECTOR,
    VTSDataType.XYZ_VECTOR,
    VTSDataType.FORCE6D_VECTOR,
    VTSDataType.SLIP_STATE,
)


def _find_model_path(weight_dir, sn):
    """在权重目录中查找匹配SN的模型文件，返回 (model_path, depth_model_path) 或 (None, None).

    查找规则：
    1. weight_dir/{sn}/{sn}.onnx.enc 作为 force_model_path
    2. weight_dir/{sn}/ 下任意 .onnx.enc 文件作为 force_model_path
    3. weight_dir/{sn}/depth/ 下的 .onnx 文件作为 depth model
    """
    if not weight_dir or not os.path.isdir(weight_dir) or not sn:
        return None, None

    sn_upper = sn.upper()
    sn_folder = None
    for entry in os.listdir(weight_dir):
        entry_path = os.path.join(weight_dir, entry)
        if os.path.isdir(entry_path) and entry.upper() == sn_upper:
            sn_folder = entry_path
            break
    if not sn_folder:
        return None, None

    # 查找 force model: 优先 {sn}.onnx.enc，其次任意 .onnx.enc
    force_model = None
    preferred = os.path.join(sn_folder, f"{sn}.onnx.enc")
    if os.path.isfile(preferred):
        force_model = preferred
    else:
        for f in os.listdir(sn_folder):
            fpath = os.path.join(sn_folder, f)
            if os.path.isfile(fpath) and f.endswith(".onnx.enc"):
                force_model = fpath
                break

    return force_model, None


class SensorWorker(QThread):
    data_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str, str)
    sensor_info = pyqtSignal(str)
    fps_updated = pyqtSignal(float)
    connected = pyqtSignal()
    disconnected = pyqtSignal()
    no_signal = pyqtSignal()  # 无新帧（VTS-5004 / 传感器拔掉），对应行应显示“无信号”
    weight_status = pyqtSignal(bool, str)
    calibrated = pyqtSignal()  # 重新校准完成：遮层需要按下一帧重算一次

    def __init__(self, config, marker_size=9, marker_offsets=None, weight_dir=None,
                 display_freq=15, heavy_freq=30, parent=None):
        super().__init__(parent)
        self._config = config
        self._marker_size = marker_size
        self._marker_offsets = marker_offsets or [10, 10, 10, 10]
        self._weight_dir = weight_dir
        self._display_interval = 1.0 / max(display_freq, 1)
        # 重推理目标间隔。实际间隔会按实测耗时动态调整：耗时大时让重推理占满循环
        # （视频帧率 == 重推理帧率，避免 marker/diff 视频重复帧卡顿）；耗时小时仍补
        # 轻量帧保留高 fps 原始图。详见运行循环中的 cost 反馈。
        self._heavy_target_interval = 1.0 / max(float(heavy_freq), 1.0)
        self._heavy_interval = self._heavy_target_interval
        self._heavy_cost = 0.0           # 重推理耗时的 EWMA（秒）
        self._running = False
        # 停止意图：与采集循环的 _running 分开，保证「还没开始采集就被要求停止」
        # 的线程在打开/标定完成后立刻退出，而不是白跑一遍完整的开相机流程。
        self._stop_requested = False
        self._vtsensor = None
        self._do_calibrate = False
        # 最新一帧合并数据：供数据采集线程复用同一台设备（不再二次打开相机）
        self._latest = {}
        self._latest_lock = threading.Lock()
        self._last_data_ts = 0.0  # 最近一次成功取到数据的时间（单调递增时钟）

    def run(self):
        try:
            # 启动前已被要求停止（例如刚点连接就返回首页）：直接退出，别去开相机
            if self._stop_requested:
                return

            force_model_path = None
            if self._weight_dir:
                sn = self._config.SN if hasattr(self._config, 'SN') else ''
                if not sn:
                    self.error_occurred.emit(
                        "无法获取传感器序列号(SN)",
                        "请检查传感器是否正确连接"
                    )
                    return
                force_model_path, _ = _find_model_path(self._weight_dir, sn)
                if force_model_path:
                    self.weight_status.emit(True, f"已加载自定义权重: {os.path.basename(force_model_path)}")
                else:
                    self.error_occurred.emit(
                        f"未找到与当前传感器SN({sn})匹配的权重文件",
                        f"请在权重目录中确认:\n"
                        f"1. 存在名为 \"{sn}\" 的子文件夹\n"
                        f"2. 子文件夹中包含 \"{sn}.onnx.enc\" 或其他 .onnx.enc 文件\n\n"
                        f"当前权重目录: {self._weight_dir}"
                    )
                    return
            else:
                self.error_occurred.emit(
                    "未设置权重目录",
                    "请先选择自定义权重目录"
                )
                return

            kwargs = dict(
                config=self._config,
                marker_size=self._marker_size,
                marker_offsets=self._marker_offsets,
            )
            if force_model_path:
                kwargs["force_model_path"] = force_model_path

            with _OPEN_LOCK:
                # 打开+标定在锁内串行进行，避免 MSMF 并发开流竞态
                self._vtsensor = VTSensor(**kwargs)
                self._vtsensor.calibrate()
            # 打开/标定期间可能已被要求停止：直接走 finally 释放相机
            if self._stop_requested:
                return
            self.sensor_info.emit(str(self._vtsensor.sensor_type.value))
            self.connected.emit()

            frame_count = 0
            last_fps_time = time.time()
            last_display_time = 0.0
            last_heavy_time = 0.0
            merged = {}          # 合并后的最新数据：轻量帧只刷新 warp/raw/time，重量结果保留上一帧
            self._running = True

            while self._running:
                if self._do_calibrate:
                    self._vtsensor.calibrate()
                    self._do_calibrate = False
                    self.calibrated.emit()
                    merged = {}
                    last_heavy_time = 0.0
                    continue

                now = time.time()
                heavy_call = now - last_heavy_time >= self._heavy_interval
                if heavy_call:
                    # 重量推理帧：深度 + marker + 力，按 heavy_freq 限速。
                    data_types = _HEAVY_DATA_TYPES + _LIGHT_DATA_TYPES
                    last_heavy_time = now
                    t_heavy = time.perf_counter()
                else:
                    # 轻量帧：只取 warp/raw + 时间戳，重量结果沿用上一帧。
                    data_types = _LIGHT_DATA_TYPES

                try:
                    data = self._vtsensor.collect_sensor_data(*data_types)
                    if heavy_call:
                        # 关键：重推理耗时往往远大于轻量帧间隔。若仍按固定间隔插入
                        # 中间轻量帧，marker/diff 会在视频里被大量重复（8fps 重推理 +
                        # 80fps 视频 => 每帧重复约 10 次，肉眼即为「卡顿/冻帧」）。
                        # 这里让重推理「占满」循环：间隔下限取实测耗时，使耗时较大时
                        # 每帧都做重推理（视频帧率 == 重推理帧率，无重复帧）；耗时很小时
                        # 仍按目标帧率补轻量帧，保留高 fps 原始图。
                        cost = time.perf_counter() - t_heavy
                        self._heavy_cost = (cost if self._heavy_cost <= 0
                                            else 0.5 * self._heavy_cost + 0.5 * cost)
                        # 间隔上限取 4 倍目标：既让常态重推理占满循环（无重复帧），
                        # 又不让首次预热/模型加载的偶发超长耗时把出流长时间拖成轻量帧。
                        floor = min(self._heavy_cost * 0.9,
                                    self._heavy_target_interval * 4.0)
                        self._heavy_interval = max(self._heavy_target_interval,
                                                   floor, 1.0 / 120.0)
                except VTSError as e:
                    print(e)
                    if _is_no_frame_error(e):
                        # 无新帧（传感器拔掉）：停止采集，不再向外推送画面。
                        # 通知 UI 把这一路重置为“无信号”，避免停留在最后一帧造成误判。
                        # 不做连续失败计数：实测中错误帧与成功帧会交替出现。
                        self.no_signal.emit()
                        return
                    raise

                merged.update(data)

                with self._latest_lock:
                    self._latest = dict(merged)
                    self._last_data_ts = time.monotonic()

                if now - last_display_time >= self._display_interval:
                    # print(merged)
                    self.data_ready.emit(dict(merged))
                    last_display_time = now

                frame_count += 1
                elapsed = now - last_fps_time
                if elapsed >= 1.0:
                    self.fps_updated.emit(frame_count / elapsed)
                    frame_count = 0
                    last_fps_time = now

        except VTSError as e:
            self.error_occurred.emit(str(e), str(e.suggestion))
        except Exception as e:
            self.error_occurred.emit(str(e), "")
        finally:
            # 先清状态：release() 在拔线/掉流时可能抛 VTS-5004（No new frame within），
            # 不能让它覆盖 run() 中已处理的错误，也不能阻止 disconnected 信号。
            self._running = False
            sensor = self._vtsensor
            self._vtsensor = None
            if sensor is not None:
                try:
                    sensor.release()
                except Exception as e:  # noqa: BLE001 清理失败不影响线程退出
                    if not _is_no_frame_error(e):
                        print(f"[SensorWorker] release failed: {e}")
            self.disconnected.emit()

    def latest_data(self):
        """返回最近一次采集合并后的完整数据（含全部已请求类型）。

        数据采集线程通过它复用本线程已经打开的相机，避免同一设备被二次打开。
        """
        with self._latest_lock:
            return dict(self._latest)

    def has_streaming_data(self, max_age=_STREAM_STALE_SEC):
        """是否连接成功且近期持续有数据出流。

        打开/标定完成前没有帧，掉线或无信号后时间戳停止刷新；两种情况都
        视为未连接成功，供「开始保存」前的逐路校验使用。
        """
        with self._latest_lock:
            return (self._running and self._last_data_ts > 0
                    and time.monotonic() - self._last_data_ts <= max_age)

    def stop(self):
        self._stop_requested = True
        self._running = False

    def calibrate(self):
        self._do_calibrate = True
