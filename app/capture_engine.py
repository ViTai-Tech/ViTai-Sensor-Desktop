# coding=utf-8
"""ViTai 传感器数据采集引擎（供 app.widgets.capture_config 复用）。

只保留「采集」相关的可复用部分，界面由宿主提供：
    - DataCaptureWorker / SegmentRecorder：后台采集 + 分段写盘（episode）
    - FingerAssignWidget：左右手 ↔ SN 标定与配置持久化
    - ColorCheckBox / tr() / STRINGS：共享的自绘复选框与中英文文案
配置项与录制控件在 app/widgets/capture_config.py；实时预览由宿主查看器负责。

依赖: PyQt6、pyvitaisdk、opencv、numpy（安装步骤见 README）。
力模型解析 / 滑动状态等工具已内联在本文件内，无其它项目内依赖。
"""
import csv
import json
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QPointF, QRect, QRectF
from PyQt6.QtGui import QColor, QPainter, QPalette, QPen
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QGroupBox, QLabel, QVBoxLayout, QWidget,
)
from app.sdk import VTSDataType, VTSDeviceFinder, VTSensor, VTSError

# --------------------------------------------------------------------------- #
# 路径与常量
# --------------------------------------------------------------------------- #
# 运行期可写数据不能放在 __file__ 下：PyInstaller onefile 会把模块解包到
# _MEIxxxx 临时目录，退出即删除，录制数据会“保存后立即消失”。
# 源码运行仍沿用 app/capture_client/；打包版优先放 exe 同级目录，
# 不可写时（如装在 Program Files）回退到当前用户的应用数据目录。
DATA_ENV = "VITAI_DATA_DIR"


def _is_writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".vitai_write_test")
        with open(probe, "w"):
            pass
        os.remove(probe)
        return True
    except OSError:
        return False


def _user_data_root() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "ViTaiViewer"


def _resolve_data_ae() -> str:
    override = (os.environ.get(DATA_ENV) or "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent / "capture_client"
        if _is_writable(str(exe_dir)):
            return str(exe_dir)
        return str(_user_data_root() / "capture_client")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_client")


DATA_AE = _resolve_data_ae()
DATA_DIR = os.path.join(DATA_AE, "data")
CONFIG_DIR = os.path.join(DATA_AE, "config")     # 配置文件目录（capture_client/config/）

# 打包时 sensor_fingers.json 作为“默认模板”只读打进包里；用户实际读写的是上面的
# CONFIG_DIR。首次运行若外部配置不存在，则读取包内默认值，后续修改不再被覆盖。
def _default_config_path() -> Path:
    if getattr(sys, "frozen", False):
        bundle = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
        return bundle / "app" / "capture_client" / "config" / "sensor_fingers.json"
    return Path(__file__).resolve().parent / "capture_client" / "config" / "sensor_fingers.json"


# 手指 ↔ SN 标定：固定左右手两组，每手 5 指；下拉框全局唯一。
HANDS = ["right", "left"]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
CAPTURE_CONFIG_PATH = os.path.join(CONFIG_DIR, "sensor_fingers.json")


# --------------------------------------------------------------------------- #
# 国际化：中/英切换（LANG 全局 + tr() 取词 + set_language() 触发控件刷新）
# --------------------------------------------------------------------------- #
LANG = "zh"   # 当前语言：zh / en

STRINGS = {
    # 应用 / 面板
    "app_title": {"zh": "ViTai 传感器数据采集", "en": "ViTai Sensor Data Capture"},
    "panel_subtitle": {
        "zh": "数据录制步骤： 检测并连接设备 → （五指）为手指选 SN  → 用「开始保存/停止保存」录制 episode。q / Esc 或点击按钮可停止。",
        "en": "Detect → assign SN to fingers → record episodes with Start/Stop Saving. q / Esc to stop.",
    },
    
    # 手 / 手指
    "hand_right": {"zh": "右手", "en": "Right hand"},
    "hand_left": {"zh": "左手", "en": "Left hand"},
    "finger_thumb": {"zh": "拇指", "en": "Thumb"},
    "finger_index": {"zh": "食指", "en": "Index"},
    "finger_middle": {"zh": "中指", "en": "Middle"},
    "finger_ring": {"zh": "无名指", "en": "Ring"},
    "finger_pinky": {"zh": "小指", "en": "Pinky"},
    "fingers_count": {"zh": "{hand} · {n} 根手指", "en": "{hand} · {n} fingers"},
    "unassigned": {"zh": "（未分配）", "en": "(Unassigned)"},
    # 按钮
    "btn_import": {"zh": "导入配置 [可选]", "en": "Import Config [Optional]"},
    "btn_start": {"zh": "开始采集", "en": "Start Capture"},
    "btn_stop": {"zh": "停止采集", "en": "Stop Capture"},
    "btn_recalib": {"zh": "重新标定", "en": "Recalibrate"},
    # 存储设置
    "store_title": {"zh": "存储设置", "en": "Storage"},
    "folder_placeholder": {"zh": "选择或输入数据保存文件夹", "en": "Choose or enter a save folder"},
    "btn_browse": {"zh": "浏览…", "en": "Browse…"},
    "folder_dialog_title": {"zh": "选择保存文件夹", "en": "Choose save folder"},
    "label_folder": {"zh": "保存文件夹", "en": "Save folder"},
    "label_path": {"zh": "保存路径", "en": "Save path"},
    # 保存内容（与 SAVE_TYPES 中的 SDK 类型名一一对应）
    "save_group": {"zh": "保存数据类型", "en": "Save Content"},
    "save_select_all": {"zh": "全选", "en": "Select All"},
    "save_CALIBRATE_IMG": {"zh": "CALIBRATE_IMG", "en": "Calibrate image (calibrate.png)"},
    "save_WARPED_IMG": {"zh": "WARPED_IMG", "en": "Warped image"},
    "save_RAW_IMG": {"zh": "RAW_IMG", "en": "Raw image"},
    "save_DEPTH_MAP": {"zh": "DEPTH_MAP", "en": "Depth map (incl. baseline)"},
    "save_DIFF_IMG": {"zh": "DIFF_IMG", "en": "Diff image"},
    "save_MARKER_IMG": {"zh": "MARKER_IMG", "en": "Marker image"},
    "save_MARKER_ORIGIN_VECTOR": {"zh": "MARKER_ORIGIN_VECTOR", "en": "Marker origin vector (incl. baseline)"},
    "save_MARKER_CURRENT_VECTOR": {"zh": "MARKER_CURRENT_VECTOR", "en": "Marker current vector"},
    "save_MARKER_OFFSET_VECTOR": {"zh": "MARKER_OFFSET_VECTOR", "en": "Marker offset vector"},
    "save_XYZ_VECTOR": {"zh": "XYZ_VECTOR", "en": "XYZ vector"},
    "save_FORCE6D_VECTOR": {"zh": "FORCE6D_VECTOR", "en": "6-axis force vector"},
    "save_SLIP_STATE": {"zh": "SLIP_STATE", "en": "Slip state"},
    # 任务录制
    "seg_title": {"zh": "任务录制", "en": "Task Recording"},
    "btn_seg_start": {"zh": "开始保存", "en": "Start Saving"},
    "btn_seg_end": {"zh": "停止保存", "en": "Stop Saving"},
    "seg_hint_idle": {
        "zh": "点「开始保存」开始录制一个 episode，点「停止保存」结束。",
        "en": "Click Start Saving to record an episode, Stop Saving to end.",
    },
    # 状态
    "status_ready": {"zh": "就绪。", "en": "Ready."},
    # DataCaptureWorker
    "cap_opening": {"zh": "开始打开并标定 {n} 台传感器（可能较慢，请耐心等待）...", "en": "Opening and calibrating {n} sensor(s) (may take a while)..."},
    "cap_not_found": {"zh": "未找到设备 {sn}（{lbl}），跳过。", "en": "Device {sn} ({lbl}) not found, skipped."},
    "cap_calibrating": {"zh": "标定 {sn}（{lbl}）...", "en": "Calibrating {sn} ({lbl})..."},
    "cap_opened": {"zh": "已打开并标定: {sn}", "en": "Opened and calibrated: {sn}"},
    "cap_open_fail": {"zh": "打开 {sn} 失败: {e}", "en": "Failed to open {sn}: {e}"},
    "cap_none": {"zh": "没有成功打开任何传感器。", "en": "No sensor opened successfully."},
    "cap_streaming": {"zh": "开始出流 {n} 路（点「开始保存」录制 episode，q / Esc 停止）", "en": "Streaming {n} channel(s) (click Start Saving to record, q / Esc to stop)"},
    "cap_read_err": {"zh": "读取 {sn} 出错: {e}", "en": "Error reading {sn}: {e}"},
    "cap_no_signal": {
        "zh": "{sn} 无信号：已保留此前采集的数据，之后该路按缺口标记写入，不影响其它传感器。",
        "en": "{sn} has no signal: data collected so far is kept; this channel is gap-marked from now on; other sensors are unaffected.",
    },
    "cap_stopped": {"zh": "已停止采集。", "en": "Capture stopped."},
    "cap_fatal": {"zh": "采集线程异常终止: {e}", "en": "Capture thread crashed: {e}"},
    "cap_force_model": {
        "zh": "{sn} 力模型: {name}（来源 {src}；标定期间该指请勿按压）",
        "en": "{sn} force model: {name} (from {src}; keep this finger unloaded while calibrating)",
    },
    "cap_force_fail": {
        "zh": "{sn} 力模型不可用: {e} —— 该传感器不记录力",
        "en": "{sn} force model unavailable: {e} - this sensor records no force",
    },
    "cap_slip_fail": {
        "zh": "{sn} 滑动检测不可用: {e} —— 该传感器不记录 slip",
        "en": "{sn} slip detection unavailable: {e} - this sensor records no slip",
    },
    "recalibrated": {"zh": "已重新标定，基线已重建。", "en": "Recalibrated; baselines rebuilt."},
    "episode_ended_detail": {
        "zh": "本段 episode 已结束：{frames} 帧，约 {size} MB，写盘丢帧 {dropped}。",
        "en": "Episode ended: {frames} frames, ~{size} MB, {dropped} writer-dropped.",
    },
    "episode_discarded": {
        "zh": "已丢弃当前录制的 episode：{desc}",
        "en": "Discarded current recording episode: {desc}",
    },
    "cap_episode_start": {"zh": "开始录制 episode -> {desc}", "en": "Started recording episode -> {desc}"},
    "calibrate_saved": {"zh": "已保存标定图 {sns}/calibrate.png",
                        "en": "Saved calibrate.png for {sns}"},
    "calibrate_fail": {"zh": "CALIBRATE_IMG 未取到图像（{sns}），calibrate.png 未保存",
                       "en": "No image for CALIBRATE_IMG ({sns}); calibrate.png not saved"},
    "start_no_type_title": {"zh": "未勾选保存内容", "en": "Nothing selected"},
    "start_no_type_msg": {
        "zh": "请先在「保存数据类型」中至少勾选一个类型后再保存。",
        "en": "Select at least one data type under Save Content before saving.",
    },
    # 配置导入
    "cfg_read_fail": {"zh": "读取配置文件失败: {e}", "en": "Failed to read config file: {e}"},
    "cfg_format_err": {"zh": "配置文件格式错误：顶层应为 {\"right\": {...}, \"left\": {...}}。", "en": "Invalid config format: top level should be {\"right\": {...}, \"left\": {...}}."},
    "cfg_imported": {"zh": "已导入 {applied} 项，自动匹配 {matched} 项。", "en": "Imported {applied} item(s), matched {matched}."},
    "cfg_unmatched": {"zh": "（未匹配项：设备未检测到或 SN 不一致，检测到后会再自动匹配）", "en": " (unmatched: device not detected or SN mismatch; will auto-match once detected)"},
    # 采集面板动作
    "import_dialog_title": {"zh": "导入配置文件", "en": "Import config file"},
    "import_filter": {"zh": "配置文件 (*.json)", "en": "Config file (*.json)"},
    "import_warn_title": {"zh": "导入配置", "en": "Import config"},
    "start_no_device_title": {"zh": "未检测到设备", "en": "No devices detected"},
    "start_no_device_msg": {"zh": "请先在顶部 DevicePanel 刷新并连接传感器。", "en": "Refresh and connect sensors in the DevicePanel first."},
    "starting": {"zh": "正在标定并出流…", "en": "Calibrating and streaming..."},
    "shutdown_timeout": {"zh": "等待采集线程退出超时。", "en": "Timed out waiting for capture thread to exit."},
    "episode_flush_timeout": {"zh": "等待录制数据落盘超时，数据可能仍在写入中。", "en": "Timed out waiting for recording data to flush."},
    "seg_no_task_title": {"zh": "未选择保存文件夹", "en": "No save folder"},
    "seg_no_task_msg": {"zh": "请先在「存储设置」里选择保存文件夹。", "en": "Choose a save folder under Storage first."},
    "baseline_confirm_title": {"zh": "提示", "en": "Info"},
    "baseline_confirm_msg": {
        "zh": "请确认所有传感器已经连接成功（有数据出流）并且当前未被按压。是否继续？",
        "en": "Make sure no sensor is being pressed. Continue?",
    },
    "hint_no_stream": {"zh": "尚未出流——请先点「开始采集」。", "en": "Not streaming — click Start Capture first."},
    "hint_ready": {"zh": "点「开始保存」开始录制一个 episode。", "en": "Click Start Saving to record an episode."},
    "hint_recording": {"zh": "录制中：点「停止保存」结束本段 episode_<N>。", "en": "Recording: click Stop Saving to end episode_<N>."},
    "episode_recording": {"zh": "录制中 -> {desc}", "en": "Recording -> {desc}"},
}


def tr(key, **kw):
    """返回当前语言下 key 的文案；kw 用作 str.format 占位。"""
    s = STRINGS[key][LANG]
    return s.format(**kw) if kw else s


_RETRANSLATE = []   # 语言切换回调，刷新静态控件文案


def set_language(lang):
    global LANG
    LANG = lang
    for cb in _RETRANSLATE:
        cb()


def _finger_labels():
    """按采集顺序生成 label 列表：右手拇指→小指，再左手拇指→小指。"""
    return [f"{hand}_{finger}" for hand in HANDS for finger in FINGERS]


# --------------------------------------------------------------------------- #
# 力模型解析 / 滑动状态（内联实现；原先复用 debug_read_all_sensors.py，现已独立）
# --------------------------------------------------------------------------- #
# 滑动状态（VTSlipState）：1 CONTACT / 2 INCIPIENT_SLIP / 3 PARTIAL_SLIP
# 4 COMPLETE_SLIP / 5 NO_OBJ / 6 STEADY_HOLD；-1 表示本帧没取到
SLIP_STATE_DOC = (
    "1=CONTACT 2=INCIPIENT_SLIP 3=PARTIAL_SLIP 4=COMPLETE_SLIP 5=NO_OBJ "
    "6=STEADY_HOLD; -1 = not available"
)

# 厂商按 SN 下发的力权重目录（自动索引，无需额外配置）：
#     LM_sensor_force_weight/<SN>/<SN>.onnx.enc|.trt.enc|.rknn.enc + normalization_params.json
# 依次在 VITAI_FORCE_WEIGHT_DIR 环境变量、脚本目录、DATA_DIR、当前目录、家目录下查找同名目录。
FORCE_WEIGHT_DIRNAME = "LM_sensor_force_weight"
FORCE_WEIGHT_ENV = "VITAI_FORCE_WEIGHT_DIR"
# 后端优先级；每个后端先试加密版（.enc）再试明文。onnx 是通用后端（onnxruntime 是力模块的硬依赖），
# trt/rknn 只在对应设备上可用 —— 可用性交给 vitai_force 自己的运行时检查否决。
FORCE_WEIGHT_BACKENDS = (".onnx", ".trt", ".rknn")

def _force_weight_dirs() -> List[str]:
    """LM_sensor_force_weight 的候选目录（只保留真实存在的，去重保序）。"""
    cands = []
    env = (os.environ.get(FORCE_WEIGHT_ENV) or "").strip()
    if env:
        # 环境变量既可以直接指向权重目录，也可以指向它的父目录
        cands.append(env if os.path.basename(env.rstrip(os.sep)) == FORCE_WEIGHT_DIRNAME
                     else os.path.join(env, FORCE_WEIGHT_DIRNAME))
    for base in (DATA_AE, DATA_DIR, os.getcwd(), os.path.expanduser("~")):
        cands.append(os.path.join(base, FORCE_WEIGHT_DIRNAME))
    out, seen = [], set()
    for c in cands:
        c = os.path.abspath(c)
        if c not in seen and os.path.isdir(c):
            seen.add(c)
            out.append(c)
    return out


def _force_weight_usable(path: str) -> bool:
    """该权重文件在当前机器上能否加载（后缀/运行时）；用 vitai_force 自己的检查，避免自行猜测。"""
    try:
        from vitai_force.utils import resolve_force_model_path
    except Exception:  # noqa: BLE001 没有 vitai_force 时只按后缀兜底
        return path.lower().endswith((".onnx", ".onnx.enc"))
    try:
        resolve_force_model_path(path)
        return True
    except Exception:  # noqa: BLE001
        return False


_FORCE_WEIGHT_INDEX: Dict[str, Tuple[float, Dict[str, str]]] = {}


def _scan_force_weight_dir(root: str, force: bool = False) -> Dict[str, str]:
    """扫一个权重根目录 -> {SN: 权重文件路径}（带缓存，目录内容变了自动重扫）。

    每个 <SN>/ 目录里按 FORCE_WEIGHT_BACKENDS 的顺序挑第一个能在本机加载的权重；
    文件不以 SN 命名时退回到「目录里该后端唯一的那个文件」。force=True 忽略缓存重扫。
    """
    try:
        stamp = os.stat(root).st_mtime
    except OSError:
        return {}
    cached = _FORCE_WEIGHT_INDEX.get(root)
    if not force and cached is not None and cached[0] == stamp:
        return cached[1]

    index: Dict[str, str] = {}
    try:
        names = sorted(os.listdir(root))
    except OSError:
        names = []
    for name in names:
        sn_dir = os.path.join(root, name)
        if not os.path.isdir(sn_dir):
            continue
        try:
            files = sorted(os.listdir(sn_dir))
        except OSError:
            continue
        picked = None
        for backend in FORCE_WEIGHT_BACKENDS:
            for suffix in (backend + ".enc", backend):
                cand = os.path.join(sn_dir, name + suffix)
                if os.path.isfile(cand) and _force_weight_usable(cand):
                    picked = cand
                    break
            if picked:
                break
        if picked is None:  # 文件名与 SN 不一致时，取该目录里此后端能用的第一个
            for backend in FORCE_WEIGHT_BACKENDS:
                cands = [os.path.join(sn_dir, f) for f in files
                         if f.lower().endswith((backend, backend + ".enc"))]
                cands = [c for c in cands if _force_weight_usable(c)]
                if cands:
                    picked = cands[0]
                    break
        if picked:
            index[name] = picked
            index.setdefault(name.upper(), picked)
    _FORCE_WEIGHT_INDEX[root] = (stamp, index)
    return index


def _force_weight_for_sn(sn: str) -> Optional[str]:
    """按 SN 在 LM_sensor_force_weight/ 里找权重文件（找不到返回 None）。"""
    if not sn:
        return None
    for root in _force_weight_dirs():
        index = _scan_force_weight_dir(root)
        path = index.get(sn) or index.get(sn.upper())
        if not path:  # 没命中就忽略缓存重扫一次：权重复制进行中/后加的 SN 也能认出来
            index = _scan_force_weight_dir(root, force=True)
            path = index.get(sn) or index.get(sn.upper())
        if path:
            return path
    return None


def _force_model_tag(path: Optional[str]) -> str:
    """日志用：力模型的来源标签（只可能来自厂商按 SN 下发的权重目录）。"""
    if not path:
        return "无"
    ap = os.path.abspath(path)
    for root in _force_weight_dirs():
        if ap.startswith(os.path.abspath(root) + os.sep):
            return "LM_sensor_force_weight"
    return "其它路径"


def _resolve_force_model_path(sn: str) -> Optional[str]:
    """解析某传感器的力模型路径：只认厂商按 SN 下发的 LM_sensor_force_weight/<SN>/ 权重。

    取不到就返回 None，调用方应据此**不要**请求 6 维力（只记形变），
    而不是硬请求让它整帧读失败（SDK 请求 FORCE6D_VECTOR 时必须已配置力模型）。
    """
    return _force_weight_for_sn(sn)


def _force_data_types():
    """返回本 SDK 版本可用的 (6D 力, 滑动状态) 数据类型；老版本缺失的为 None。"""
    return (getattr(VTSDataType, "FORCE6D_VECTOR", None),
            getattr(VTSDataType, "SLIP_STATE", None))


def _force6d_vector(value) -> np.ndarray:
    """把 SDK 返回的 FORCE6D_VECTOR 规整成 (6,) float32 = [Fx,Fy,Fz,Tx,Ty,Tz]。

    兼容 (6,) 与 (N,M,6)（后者对前两维取均值），取不到时返回全 NaN。
    """
    out = np.full(6, np.nan, dtype=np.float32)
    if value is None:
        return out
    a = np.asarray(value, dtype=np.float32)
    if a.size == 0:
        return out
    if a.ndim >= 2 and a.shape[-1] >= 6:
        return a[..., :6].reshape(-1, 6).mean(axis=0).astype(np.float32)
    flat = a.reshape(-1)
    out[:min(6, flat.size)] = flat[:min(6, flat.size)]
    return out


# --------------------------------------------------------------------------- #
# 采集工具函数
# --------------------------------------------------------------------------- #


def _raw_to_bgr(img):
    """把任意原始帧转成可写 mp4 的 uint8 BGR (H,W,3)；不认识的格式返回 None。"""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    if a.ndim == 3:
        c = a.shape[2]
        if c == 1:
            return cv2.cvtColor(a[:, :, 0], cv2.COLOR_GRAY2BGR)
        if c == 3:
            return a.copy()
        if c == 4:
            return cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
    return None


def _imwrite_png(path, bgr):
    """写 PNG：cv2.imwrite 在 Windows 中文路径下静默失败，改用 imencode + 二进制写。

    同目录的 mp4（VideoWriter）与 npy（np.save）都能处理中文路径，
    唯独 imwrite 走 OpenCV 自己的文件 API，不支持非 ASCII 路径。
    """
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return False
    try:
        with open(path, "wb") as f:
            f.write(buf.tobytes())
        return True
    except OSError:
        return False


def _capture_still_image(sensor):
    """从传感器上即时取一张可用于 calibrate.png 的静态图；取不到返回 None。"""
    for attr in ("get_warped_frame", "get_raw_frame"):
        fn = getattr(sensor, attr, None)
        if not callable(fn):
            continue
        try:
            img = fn()
        except Exception:  # noqa: BLE001 取静态图失败不影响录制
            img = None
        if img is not None:
            return img
    return None


def _sanitize_name(name, default):
    """清洗用户输入的目录/文件名：去路径分隔符与非法字符，返回安全单级名。"""
    s = (name or "").strip().replace("\\", "/").strip("/").replace("/", "_")
    for ch in '<>:"|?*':
        s = s.replace(ch, "_")
    return s.strip(" .") or default


def _next_episode_index(base_dir):
    """扫描 <base_dir>/ 下已有的 episode_* 目录，返回下一个索引（从 0 开始）。"""
    base = base_dir
    if not os.path.isdir(base):
        return 0
    idxs = []
    for name in os.listdir(base):
        if name.startswith("episode_") and os.path.isdir(os.path.join(base, name)):
            try:
                idxs.append(int(name.split("_", 1)[1]))
            except ValueError:
                pass
    return (max(idxs) + 1) if idxs else 0


# --------------------------------------------------------------------------- #
# 分段写盘与采集
# --------------------------------------------------------------------------- #
SEGMENT_FRAMES = 9000   # 分段帧数（30fps × 5 分钟）；所有数据类型的段边界按帧号对齐
RECORD_FPS = 30.0       # 落盘帧率：从高帧率出流抽帧到 30fps，视频播放速度 = 真实采集速度
# 可勾选的保存类型：直接用 SDK 的 VTSDataType 名称，勾选集合 / 落盘目录 / 文案 key 均以此为准
SAVE_TYPES = ("CALIBRATE_IMG", "WARPED_IMG", "RAW_IMG", "DEPTH_MAP", "DIFF_IMG", "MARKER_IMG",
              "MARKER_ORIGIN_VECTOR", "MARKER_CURRENT_VECTOR", "MARKER_OFFSET_VECTOR",
              "XYZ_VECTOR", "FORCE6D_VECTOR", "SLIP_STATE")
SAVE_DTYPES = {name: getattr(VTSDataType, name) for name in SAVE_TYPES
               if hasattr(VTSDataType, name)}
# 图像类按帧写 mp4；数组类按帧写 npy（DEPTH_MAP 单独走增量写，其余攒段内 list）。
# CALIBRATE_IMG 只作为传感器目录根部的 calibrate.png 保存，不建目录、不逐帧落盘。
VIDEO_SAVE_TYPES = ("RAW_IMG", "WARPED_IMG", "DIFF_IMG", "MARKER_IMG")
ARRAY_SAVE_TYPES = ("MARKER_ORIGIN_VECTOR", "MARKER_CURRENT_VECTOR",
                    "MARKER_OFFSET_VECTOR", "XYZ_VECTOR", "FORCE6D_VECTOR", "SLIP_STATE")


def _save_dir(kind):
    """落盘目录统一用 SDK 类型名的小写（WARPED_IMG -> warped_img）。"""
    return kind.lower()


def _npy_header(shape, descr, total=None):
    """构造 npy v1.0 头部字节；total 指定时补齐到该总长度（段尾按实际帧数重写同长头用）。"""
    d = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (descr, repr(tuple(shape)))
    base = 10 + len(d) + 1   # magic(6) + ver(2) + hlen(2) + dict + '\n'
    pad = ((64 - base % 64) % 64) if total is None else (total - base)
    if pad < 0:
        raise ValueError("npy header target length too small")
    s = d + " " * pad + "\n"
    return b"\x93NUMPY\x01\x00" + (len(s)).to_bytes(2, "little") + s.encode("latin1")


class _NpySegWriter:
    """大数组 npy 段的增量写：开头按 SEGMENT_FRAMES 写头，逐帧 tofile 追加（内存零累积），
    收尾按实际帧数重写同长头并截断。帧数据必须定形状定 dtype。"""

    def __init__(self, path, frame_shape, descr):
        self._shape = tuple(frame_shape)
        self._descr = descr
        self._count = 0
        self._fb = int(np.prod(self._shape)) * np.dtype(descr).itemsize
        self._f = open(path, "wb")
        h = _npy_header((SEGMENT_FRAMES,) + self._shape, descr)
        self._hlen = len(h)
        self._f.write(h)

    @property
    def count(self):
        return self._count

    def append(self, arr):
        a = np.ascontiguousarray(arr)
        if a.shape != self._shape:
            raise ValueError(f"frame shape {a.shape} != {self._shape}")
        self._f.write(a.tobytes())
        self._count += 1

    def close(self):
        if self._f is None:
            return
        h = _npy_header((self._count,) + self._shape, self._descr, total=self._hlen)
        self._f.flush()
        self._f.seek(0)
        self._f.write(h)
        self._f.truncate(self._hlen + self._count * self._fb)
        self._f.close()
        self._f = None


class SegmentRecorder:
    """单传感器、单 episode 的分段写盘器（独立写线程，采集线程只入队，队列满丢帧计数）。

    入队 bundle 的 key 与 SAVE_TYPES 中的 SDK 类型名一致（值可为 None）。
    帧号不连续（采集丢帧/队列丢帧）时自动补位：数组类补 NaN、SLIP_STATE 补 -1、
    图像类重复上一帧，保证「段内索引 == episode 全局帧号 - 段起始帧」。
    """

    def __init__(self, episode_dir, sn, save, fps):
        self._dir = os.path.join(episode_dir, sn)
        self.save_types = set(save)
        self._fps = max(float(fps), 5.0)
        self.dropped = 0
        self._next = 0                       # 期望写入的下一帧号
        self._seg = None
        self._q = queue.Queue(maxsize=180)   # ~6s 缓冲（深度帧 1.2MB × 180 ≈ 220MB/传感器）
        self._vw = {k: None for k in VIDEO_SAVE_TYPES}
        self._last_vis = {k: None for k in VIDEO_SAVE_TYPES}
        self._last_src = {k: None for k in VIDEO_SAVE_TYPES}   # 上次转换的源数组（同一对象 = 未更新）
        self._counts = {k: 0 for k in VIDEO_SAVE_TYPES}
        self._depth = None
        self._depth_shape = None
        self._shapes = {}                    # 类型名 -> 单帧形状
        self._nan = {}
        self._small = {k: [] for k in ARRAY_SAVE_TYPES}
        self._manifest = {}
        for kind in self.save_types:
            if kind == "CALIBRATE_IMG":   # 只存根目录 calibrate.png，不建子目录
                continue
            os.makedirs(os.path.join(self._dir, _save_dir(kind)), exist_ok=True)
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    # -- 采集线程 --
    def enqueue(self, bundle):
        try:
            self._q.put_nowait(bundle)
        except queue.Full:
            self.dropped += 1

    def close(self):
        self._q.put(None)
        self._th.join()

    def manifest(self):
        return self._manifest

    # -- 写线程 --
    def _run(self):
        while True:
            b = self._q.get()
            if b is None:
                break
            try:
                self._handle(b)
            except Exception:  # noqa: BLE001 写盘异常不拖垮采集
                pass
        self._close_segment()

    def _handle(self, b):
        idx: int = int(b["idx"])
        if idx < self._next:
            return
        while self._next < idx:          # 缺口补位
            self._write_frame(self._next, None)
            self._next += 1
        self._write_frame(idx, b)
        self._next = idx + 1

    def _write_frame(self, idx, b):
        seg = (idx // SEGMENT_FRAMES) * SEGMENT_FRAMES
        if self._seg != seg:
            self._close_segment()
            self._open_segment(seg)

        def val(k):
            return None if b is None else b.get(k)

        # 图像类：缺口重复上一帧；首帧到达时回填段内欠帧
        for kind in VIDEO_SAVE_TYPES:
            if kind not in self.save_types:
                continue
            img = val(kind)
            # 重推理帧（marker/diff）在多个轻量帧里复用同一数组对象：
            # 同对象直接复用已转换的 BGR，省掉每帧 cvtColor + copy。
            if img is not None and img is self._last_src[kind]:
                bgr = self._last_vis[kind]
            else:
                bgr = _raw_to_bgr(img) if img is not None else None
                if img is not None:
                    self._last_src[kind] = img
            w = self._vw[kind]
            if w is None and bgr is not None:
                h, wd = bgr.shape[:2]
                path = os.path.join(self._dir, _save_dir(kind), f"segment_{seg:06d}.mp4")
                cand = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                                       self._fps, (wd, h))
                if cand.isOpened():
                    w = self._vw[kind] = cand
                    for _ in range(idx - seg):
                        w.write(bgr)
                        self._counts[kind] += 1
                else:
                    cand.release()
            if w is not None:
                use = bgr if bgr is not None else self._last_vis[kind]
                if use is not None:
                    w.write(use)
                    self._counts[kind] += 1
            if bgr is not None:
                self._last_vis[kind] = bgr

        # DEPTH_MAP：float32 原始深度图，段内逐帧增量写，缺口补 NaN
        if "DEPTH_MAP" in self.save_types:
            arr = val("DEPTH_MAP")
            if arr is not None and self._depth_shape is None:
                self._depth_shape = tuple(np.asarray(arr).shape)
                self._nan["DEPTH_MAP"] = np.full(self._depth_shape, np.nan, np.float32)
            if self._depth is None and self._depth_shape is not None:
                self._depth = _NpySegWriter(
                    os.path.join(self._dir, _save_dir("DEPTH_MAP"), f"segment_{seg:06d}.npy"),
                    self._depth_shape, "<f4")
                for _ in range(idx - seg):   # shape 未定时欠下的帧补 NaN
                    self._depth.append(self._nan["DEPTH_MAP"])
            if self._depth is not None:
                self._depth.append(np.asarray(
                    arr if arr is not None else self._nan["DEPTH_MAP"], np.float32))

        # 向量类小数组：攒段内 list，缺口补 NaN（shape 未定时先欠着）；slip 补 -1
        for kind in ARRAY_SAVE_TYPES:
            if kind not in self.save_types:
                continue
            arr = val(kind)
            if kind == "SLIP_STATE":
                self._small[kind].append(-1 if arr is None else int(arr))
                continue
            a = (_force6d_vector(arr) if kind == "FORCE6D_VECTOR"
                 else (None if arr is None else np.asarray(arr, np.float32)))
            if a is not None and kind not in self._shapes:
                self._shapes[kind] = a.shape
                self._nan[kind] = np.full(self._shapes[kind], np.nan, np.float32)
                missing = idx - seg - len(self._small[kind])
                if missing > 0:
                    self._small[kind].extend([self._nan[kind]] * missing)
            if kind in self._shapes:
                self._small[kind].append(a if a is not None else self._nan[kind])

    def _open_segment(self, seg):
        self._seg = seg
        self._counts = {k: 0 for k in VIDEO_SAVE_TYPES}
        self._vw = {k: None for k in VIDEO_SAVE_TYPES}
        self._depth = None
        self._small = {k: [] for k in ARRAY_SAVE_TYPES}

    def _close_segment(self):
        if self._seg is None:
            return
        seg = self._seg
        for kind in VIDEO_SAVE_TYPES:
            w = self._vw.get(kind)
            if w is not None:
                w.release()
                self._manifest.setdefault(kind, []).append(
                    {"file": f"{_save_dir(kind)}/segment_{seg:06d}.mp4",
                     "start_frame": seg, "frames": self._counts[kind]})
                self._vw[kind] = None
        if self._depth is not None:
            self._depth.close()
            self._manifest.setdefault("DEPTH_MAP", []).append(
                {"file": f"{_save_dir('DEPTH_MAP')}/segment_{seg:06d}.npy",
                 "start_frame": seg, "frames": self._depth.count})
            self._depth = None
        for kind in ARRAY_SAVE_TYPES:
            buf = self._small.get(kind)
            if buf:
                arr = np.stack(buf)
                if kind == "SLIP_STATE":
                    arr = arr.astype(np.int8)
                np.save(os.path.join(self._dir, _save_dir(kind), f"segment_{seg:06d}.npy"), arr)
                self._manifest.setdefault(kind, []).append(
                    {"file": f"{_save_dir(kind)}/segment_{seg:06d}.npy",
                     "start_frame": seg, "frames": len(buf)})
        self._small = {k: [] for k in ARRAY_SAVE_TYPES}
        self._seg = None


class _SharedSensor:
    """把渲染线程的 SensorWorker 适配成采集线程眼中的「传感器」。

    同一台相机不能被两个线程同时打开，因此采集线程不再自己开设备，而是
    复用渲染线程已经打开的那台：collect 直接返回渲染线程的最新一帧。
    """

    def __init__(self, worker):
        self._worker = worker

    def collect_sensor_data(self, *types):
        # types 只为兼容原调用签名；渲染线程已按全量类型采集
        return self._worker.latest_data()

    def get_warped_frame(self):
        return self._worker.latest_data().get(VTSDataType.WARPED_IMG)

    def get_raw_frame(self):
        return self._worker.latest_data().get(VTSDataType.RAW_IMG)

    def calibrate(self):
        # 转发给渲染线程：由它重新标定，采集端基线随后重建
        self._worker.calibrate()

    def release(self):
        # 设备归渲染线程所有，采集结束不释放
        pass


class DataCaptureWorker(QThread):
    """数据采集：标定 + 出流 + 按「开始保存 / 停止保存」录制 episode（分段落盘）。

    保存内容由 set_spec 注入的 save 集合决定（SAVE_TYPES 中的 SDK 类型名），
    决定的是「落盘哪些类型」；时间戳恒取用于帧去重，其余数据类型按可用类型请求。
    产物结构（out_dir 未指定时回退到 data/<task>/）：
        <out_dir>/episode_<N>/frames_index.csv   逐帧时间轴总表
        <out_dir>/episode_<N>/meta.json
        <out_dir>/episode_<N>/<sn>/calibrate.png
        <out_dir>/episode_<N>/<sn>/<小写类型名>/segment_XXXXXX.{mp4,npy}

    信号：
        status(str)
        streaming(bool)            开始/结束持续出流
        episode_changed(bool, str) episode 开始/停止 + 描述
    """
    status = pyqtSignal(str)
    streaming = pyqtSignal(bool)
    episode_changed = pyqtSignal(bool, str)

    def __init__(self, sensors_sn, labels, sensor_workers=None):
        super().__init__()
        self._sensors_sn = list(sensors_sn)
        self._labels = list(labels)
        # sn -> SensorWorker：共享渲染线程已打开的设备；None 表示自己打开（独立模式）
        self._sensor_workers = dict(sensor_workers) if sensor_workers else None
        self._last_ts = {}      # sn -> 上次落盘帧的时间戳（共享模式下用于去重）
        self._last_frames = {}  # sn -> 最近一次解析后的帧数据
        self._no_signal_sns = set()   # 录制中掉线的 SN：不再写入冻结的最后一帧
        self._no_signal_frame = {}    # sn -> episode 内开始无信号的帧号
        self._lock = threading.Lock()
        self._spec = None
        self._episode_start = False   # 面板请求开始一个 episode
        self._episode_stop = False    # 面板请求结束当前 episode
        self._recording = False       # 当前是否有 episode 进行中
        self._recalibrate = False     # 面板请求重新标定 + 重建基线
        self._discard = False         # 面板请求丢弃当前正在录制的 episode（停止时不落盘）
        self._active = threading.Event()
        self._active.set()

    # -- 主线程可调（线程安全） --
    def request_stop(self):
        self._active.clear()

    def set_spec(self, spec):
        with self._lock:
            self._spec = spec

    def start_episode(self):
        with self._lock:
            self._episode_start = True

    def stop_episode(self):
        with self._lock:
            # 撤销尚未被 run() 处理的「开始保存」，避免刚点开始就停止时
            # 在渲染流已停之后创建出一个没有任何数据的空 episode。
            self._episode_start = False
            self._episode_stop = True

    def request_recalibrate(self):
        with self._lock:
            self._recalibrate = True

    def episode_active(self) -> bool:
        with self._lock:
            return self._recording

    def discard_episode(self):
        """请求丢弃当前正在录制的 episode：停止采集时不再落盘，直接删除。

        仅置位标志，由 run() 的 finally 在退出时删除未完成的 episode 目录。
        """
        with self._lock:
            self._discard = True

    def mark_no_signal(self, sn):
        """某路渲染线程无新帧：只标记该路，不停止采集也不影响其它路保存。"""
        with self._lock:
            self._no_signal_sns.add(sn)

    # -- worker 线程 --
    def run(self):
        sensors = []  # [(sn, sensor), ...]
        force_models = {}   # SN -> 力模型路径（None = 该传感器只记形变，不请求 6 维力）
        rec = None
        failed = False
        seen_no_signal = set()   # 已播报过“无信号”的 SN
        try:
            self.status.emit(tr("cap_opening", n=len(self._sensors_sn)))
            sensor_labels = []
            # 6 维力：SDK 要求构造时显式给力模型，否则请求 FORCE6D_VECTOR 直接报错。
            force_type, slip_type = _force_data_types()
            if self._sensor_workers is not None:
                # 共享模式：复用渲染线程已经打开的设备，不再二次打开相机
                for sn, lbl in zip(self._sensors_sn, self._labels):
                    worker = self._sensor_workers.get(sn)
                    if worker is None or not worker.isRunning():
                        self.status.emit(tr("cap_not_found", sn=sn, lbl=lbl))
                        continue
                    sensors.append((sn, _SharedSensor(worker)))
                    sensor_labels.append(lbl)
                    force_models[sn] = "shared"
                    self.status.emit(tr("cap_opened", sn=sn))
            else:
                # 独立模式：宿主未提供渲染线程 worker 时自己打开并标定设备
                finder = VTSDeviceFinder()
                for sn, lbl in zip(self._sensors_sn, self._labels):
                    dev = finder.get_device_by_sn(sn)
                    if dev is None:
                        self.status.emit(tr("cap_not_found", sn=sn, lbl=lbl))
                        continue
                    self.status.emit(tr("cap_calibrating", sn=sn, lbl=lbl))
                    force_model_path = _resolve_force_model_path(sn) if force_type else None
                    try:
                        sensor = None
                        if force_model_path:
                            try:  # 力模型坏掉不该阻断采集：退回「无力模型」再开一次
                                sensor = VTSensor(config=dev, force_model_path=force_model_path)
                            except Exception as e:  # noqa: BLE001
                                self.status.emit(tr("cap_force_fail", sn=sn, e=e))
                                force_model_path = None
                        if sensor is None:
                            sensor = VTSensor(config=dev)
                        sensor.calibrate()
                        sensors.append((sn, sensor))
                        sensor_labels.append(lbl)
                        force_models[sn] = force_model_path
                        self.status.emit(tr("cap_opened", sn=sn))
                        if force_model_path:
                            self.status.emit(tr("cap_force_model", sn=sn,
                                                name=os.path.basename(force_model_path),
                                                src=_force_model_tag(force_model_path)))
                    except Exception as e:  # noqa: BLE001 单设备失败不影响其它
                        self.status.emit(tr("cap_open_fail", sn=sn, e=e))
            if not sensors:
                self.status.emit(tr("cap_none"))
                return

            sn_list = [sn for sn, _s in sensors]
            # 时间戳恒取（帧去重 / frames_index）；图像等类型由 SAVE_DTYPES 按需追加
            BASE_DTS = (VTSDataType.TIME_STAMP,)
            statics = {}          # SN -> {"calibrate"}（首帧标定图，供 calibrate.png 使用）
            slip_bad = set()      # 请求 SLIP_STATE 失败过的 SN（该台本次出流不再请求 slip）
            # 滚动帧率估计：只用于出流预热判断与主线程 sleep 节奏调节；
            # 视频落盘帧率固定为 RECORD_FPS（30fps），与设备原始出帧率解耦。
            frame_times = deque(maxlen=31)
            fps_est = 30.0
            scan_start_t = time.monotonic()
            self.streaming.emit(True)
            self.status.emit(tr("cap_streaming", n=len(sensors)))

            while self._active.is_set():
                with self._lock:
                    spec = self._spec or {}
                    save = set(spec.get("save") or ())
                    ep_start = self._episode_start
                    ep_stop = self._episode_stop
                    self._episode_start = False
                    self._episode_stop = False
                    recalib = self._recalibrate
                    self._recalibrate = False
                    current_ns = set(self._no_signal_sns)

                # 新掉线的路：记录从哪一帧起按缺口写入；此前已写盘的数据保持不动。
                for ns_sn in current_ns - seen_no_signal:
                    seen_no_signal.add(ns_sn)
                    self._no_signal_frame[ns_sn] = (
                        rec["next_frame"] if rec is not None else 0)
                    self.status.emit(tr("cap_no_signal", sn=ns_sn))

                # 重新标定：SDK 重设背景，基线/背景图下一帧重建
                if recalib:
                    for _sn, sensor in sensors:
                        try:
                            sensor.calibrate()
                        except Exception:  # noqa: BLE001
                            pass
                    statics = {}
                    self.status.emit(tr("recalibrated"))

                # 本帧要取的数据类型：时间戳恒取，其余按可用类型追加
                # （力/滑动受设备能力约束，见下方）
                dts = list(BASE_DTS)
                for name, dt in SAVE_DTYPES.items():
                    if name not in ("FORCE6D_VECTOR", "SLIP_STATE") and dt not in dts:
                        dts.append(dt)
                want_force = "FORCE6D_VECTOR" in save

                frames = {}   # SN -> 本帧数据 dict
                updated = False
                for sn, sensor in sensors:
                    if sn in current_ns:
                        # 该路已无新帧：latest_data() 只会返回冻结的最后一帧，
                        # 不再写入（避免制造重复旧帧）；交给 recorder 的缺口补位
                        # 写 NaN/-1 标记，其它传感器照常采集落盘。
                        continue
                    try:
                        types = list(dts)
                        # 力与滑动检测互相独立：力要力模型，slip 只要有 SLIP_STATE 类型就请求
                        use_force = (want_force and force_type is not None
                                     and bool(force_models.get(sn)))
                        use_slip = ("SLIP_STATE" in save and slip_type is not None
                                    and sn not in slip_bad)
                        if use_force:
                            types.append(force_type)
                        if use_slip:
                            types.append(slip_type)
                        try:
                            data = sensor.collect_sensor_data(*types)
                        except VTSError as e:
                            if not (use_force or use_slip):
                                raise
                            # 附加数据出问题就永久退回基础数据，不让整帧读失败
                            if use_force:
                                force_models[sn] = None
                                self.status.emit(tr("cap_force_fail", sn=sn, e=e))
                            if use_slip:
                                slip_bad.add(sn)
                                self.status.emit(tr("cap_slip_fail", sn=sn, e=e))
                            data = sensor.collect_sensor_data(*dts)
                            use_force = use_slip = False
                        ts = data.get(VTSDataType.TIME_STAMP)
                        # 共享模式下 data 是渲染线程的最新帧：同一帧不重复落盘
                        if ts is None or (sn in self._last_ts and self._last_ts[sn] == ts):
                            if sn in self._last_frames:
                                frames[sn] = self._last_frames[sn]
                            continue
                        self._last_ts[sn] = ts
                        slip_val = None
                        if use_slip:
                            sv = data.get(slip_type)
                            slip_val = None if sv is None else int(sv)
                        frames[sn] = {
                            "ts": ts,
                            "CALIBRATE_IMG": data.get(VTSDataType.CALIBRATE_IMG),
                            "RAW_IMG": data.get(VTSDataType.RAW_IMG),
                            "WARPED_IMG": data.get(VTSDataType.WARPED_IMG),
                            "DIFF_IMG": data.get(VTSDataType.DIFF_IMG),
                            "MARKER_IMG": data.get(VTSDataType.MARKER_IMG),
                            "DEPTH_MAP": data.get(VTSDataType.DEPTH_MAP),
                            "MARKER_ORIGIN_VECTOR": data.get(VTSDataType.MARKER_ORIGIN_VECTOR),
                            "MARKER_CURRENT_VECTOR": data.get(VTSDataType.MARKER_CURRENT_VECTOR),
                            "MARKER_OFFSET_VECTOR": data.get(VTSDataType.MARKER_OFFSET_VECTOR),
                            "XYZ_VECTOR": data.get(VTSDataType.XYZ_VECTOR),
                            "FORCE6D_VECTOR": (_force6d_vector(data.get(force_type))
                                               if use_force else None),
                            "SLIP_STATE": slip_val,
                        }
                        self._last_frames[sn] = frames[sn]
                        updated = True
                        # 出流首帧（或重标定后首帧）：留静态标定图供 calibrate.png 使用
                        st = statics.setdefault(sn, {})
                        if "calibrate" not in st:
                            img = frames[sn]["CALIBRATE_IMG"]
                            if img is None:
                                img = frames[sn]["WARPED_IMG"]
                            if img is None:
                                img = frames[sn]["RAW_IMG"]
                            if img is not None:
                                st["calibrate"] = np.asarray(img).copy()
                    except VTSError as e:
                        self.status.emit(tr("cap_read_err", sn=sn, e=e))

                # 滚动估计真实采集帧率（仅用于循环节奏，不用于视频写盘 fps）
                if updated:
                    frame_times.append(time.monotonic())
                    if len(frame_times) >= 2:
                        span = frame_times[-1] - frame_times[0]
                        if span > 1e-6:
                            fps_est = min(max((len(frame_times) - 1) / span, 5.0), 120.0)

                # episode 状态机：「开始保存 / 停止保存」是录制的唯一驱动。
                # 出流稳定前先不建录制器，避开首帧预热/标定抖动；
                # 请求保留在 _episode_start，下一轮再启动。
                if ep_start and rec is None:
                    # 至少采到 8 帧且出流满 0.5s，帧率估计才可靠（避开首帧预热/标定抖动）
                    if len(frame_times) < 8 or time.monotonic() - scan_start_t < 0.5:
                        if not ep_stop:   # 预热期间用户已点停止 → 取消本次启动
                            with self._lock:
                                self._episode_start = True
                    else:
                        rec = self._begin_episode(sensors, sn_list, sensor_labels,
                                                  force_models, slip_bad, statics, save)
                        if rec is not None:
                            with self._lock:
                                self._recording = True
                            self.episode_changed.emit(True, rec["describe"])
                            self.status.emit(tr("cap_episode_start", desc=rec["describe"]))
                            if rec.get("calib_status"):
                                self.status.emit(rec["calib_status"])
                elif ep_stop and rec is not None:
                    self._end_episode(rec)
                    rec = None
                    with self._lock:
                        self._recording = False
                    self.episode_changed.emit(False, "")

                # 本轮没有任何新帧（共享模式下渲染线程尚未更新）→ 不重复落盘
                if not updated:
                    self.msleep(4)
                    continue

                # 录制抽帧：渲染/出流保持设备原始帧率（UI 显示正常、不卡顿），
                # 落盘按 RECORD_FPS 均匀取样。帧号即 frames_index 行号 == 各段内
                # 全局帧号，所有类型共用同一帧号 => 仍逐帧对齐。
                # 视频用 30fps 写入，帧数 / 30 = 真实采集时长，播放速度不变。
                if rec is not None:
                    now_mono = time.monotonic()
                    if now_mono - rec["last_record_t"] >= 1.0 / RECORD_FPS:
                        # 累积目标时刻推进，避免逐次 +间隔导致漂移（实际落盘变慢）
                        if now_mono - rec["last_record_t"] > 2.0 / RECORD_FPS:
                            rec["last_record_t"] = now_mono - 1.0 / RECORD_FPS
                        rec["last_record_t"] += 1.0 / RECORD_FPS
                        idx = rec["next_frame"]
                        for sn, r in rec["recorders"].items():
                            r.enqueue(dict(frames.get(sn) or {}, idx=idx))
                        wall = datetime.now()
                        csv.writer(rec["index_f"]).writerow(
                            [idx, wall.strftime("%Y-%m-%dT%H:%M:%S.%f")]
                            + [int((frames.get(sn) or {}).get("ts") or 0) for sn in sn_list])
                        rec["next_frame"] += 1

                self.msleep(0 if fps_est >= 60 else 1)
        except Exception as e:  # noqa: BLE001 让异常原因可见，而不是静默结束线程
            failed = True
            self.status.emit(tr("cap_fatal", e=e))
        finally:
            # 收尾：仍在录制时按「保存 / 丢弃」二选一处理
            try:
                if rec is not None:
                    if self._discard:
                        # 丢弃：先关闭写线程（让其自然退出），再删除整个 episode 目录
                        for r in rec["recorders"].values():
                            r.close()
                        try:
                            rec["index_f"].close()
                        except Exception:  # noqa: BLE001
                            pass
                        shutil.rmtree(rec["episode_dir"], ignore_errors=True)
                        self.status.emit(tr("episode_discarded", desc=rec["episode_dir"]))
                    else:
                        self._end_episode(rec)
            except Exception:  # noqa: BLE001
                pass
            with self._lock:
                self._recording = False
            for _sn, sensor in sensors:
                try:
                    sensor.release()
                except Exception:  # noqa: BLE001
                    pass
            self.streaming.emit(False)
            if not failed:
                self.status.emit(tr("cap_stopped"))

    # -- episode 录制会话 --
    def _begin_episode(self, sensors, sn_list, sensor_labels, force_models, slip_bad, statics,
                       save):
        spec = self._spec or {}
        task = _sanitize_name(spec.get("task"), "unnamed")
        save = set(save)
        calib_status = None
        # episode 内的无信号起点：录制前已掉线的路从第 0 帧起按缺口标记
        with self._lock:
            ns_at_start = set(self._no_signal_sns)
        self._no_signal_frame = {sn: 0 for sn in ns_at_start}
        if not save:
            self.status.emit(tr("start_no_type_msg"))
            return None
        out_dir = (spec.get("out_dir") or "").strip()
        base_dir = os.path.abspath(os.path.expanduser(out_dir)) if out_dir else os.path.join(DATA_DIR, task)
        idx = _next_episode_index(base_dir)
        episode_dir = os.path.join(base_dir, f"episode_{idx}")
        os.makedirs(episode_dir, exist_ok=True)

        recorders = {}
        for sn in sn_list:
            ssave = set(save)
            ssave.discard("CALIBRATE_IMG")    # 已作为根目录 calibrate.png 保存，不建子目录
            if not force_models.get(sn):
                ssave.discard("FORCE6D_VECTOR")   # 无力模型：该台不落地 6 维力
            if sn in slip_bad:
                ssave.discard("SLIP_STATE")      # 该台 SLIP_STATE 请求不通：不落地 slip
            recorders[sn] = SegmentRecorder(episode_dir, sn, ssave, RECORD_FPS)

        # 静态标定图 calibrate.png：仅当勾选 CALIBRATE_IMG 时保存（严格按选择）。
        # 取图顺序：首帧静态图 statics -> 最近帧缓存 -> 即时向传感器取一张，
        # 确保「勾选了 CALIBRATE_IMG」时一定能落盘（此前若在出流刚开始就录制，
        # statics 尚为空会漏存，且 episode 只建一次不会补）。
        missing_calib = []
        saved_calib = []
        if "CALIBRATE_IMG" in save:
            for sn, sensor in sensors:
                d = os.path.join(episode_dir, sn)
                os.makedirs(d, exist_ok=True)
                img = (statics.get(sn) or {}).get("calibrate")
                if img is None:
                    last = self._last_frames.get(sn) or {}
                    img = last.get("CALIBRATE_IMG")
                    if img is None:
                        img = last.get("WARPED_IMG")
                    if img is None:
                        img = last.get("RAW_IMG")
                if img is None:
                    img = _capture_still_image(sensor)   # 即时取图兜底
                bgr = _raw_to_bgr(img) if img is not None else None
                if bgr is not None and _imwrite_png(
                        os.path.join(d, "calibrate.png"), bgr):
                    saved_calib.append(sn)
                else:
                    missing_calib.append(sn)
            # 状态延后到 run() 的 cap_episode_start 之后再发，避免被覆盖
            calib_status = None
            if missing_calib:
                calib_status = tr("calibrate_fail", sns=", ".join(missing_calib))
            elif saved_calib:
                calib_status = tr("calibrate_saved", sns=", ".join(saved_calib))

        index_f = open(os.path.join(episode_dir, "frames_index.csv"), "w", newline="")
        csv.writer(index_f).writerow(
            ["frame", "wall_time"] + [f"{sn}_ms" for sn in sn_list])
        rec = {
            "task": task,
            "episode_index": idx,
            "episode_dir": episode_dir,
            "start_time": datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f"),
            "save": save,
            "sensors": list(sensors),
            "sensor_labels": list(sensor_labels),
            "force_models": dict(force_models or {}),
            "recorders": recorders,
            "index_f": index_f,
            "next_frame": 0,
            "last_record_t": time.monotonic() - 1.0 / RECORD_FPS,  # 首帧立即落盘
            "describe": episode_dir,
            "calib_status": calib_status if "CALIBRATE_IMG" in save else None,
        }
        self._write_episode_meta(rec, "recording")
        return rec

    def _write_episode_meta(self, rec, status):
        sensors_meta = []
        for lbl, (sn, _s) in zip(rec["sensor_labels"], rec["sensors"]):
            r = rec["recorders"].get(sn)
            sensors_meta.append({
                "serial_number": sn,
                "label": lbl,
                "force_model": (rec.get("force_models") or {}).get(sn),
                "save_types": sorted(r.save_types) if r is not None else [],
                "dropped_frames": r.dropped if r is not None else 0,
                "no_signal": sn in self._no_signal_frame,
                "no_signal_from_frame": self._no_signal_frame.get(sn),
            })
        meta = {
            "recording": {"start_time": rec["start_time"], "status": status},
            "session": {
                "task": rec["task"],
                "episode_index": rec["episode_index"],
                "sensor_count": len(rec["sensors"]),
                "save_types": sorted(rec["save"]),
                "segment_frames": SEGMENT_FRAMES,
                "record_fps": RECORD_FPS,
                "frames": rec["next_frame"],
            },
            "sensors": sensors_meta,
            "segments": {sn: r.manifest() for sn, r in rec["recorders"].items()},
        }
        try:
            with open(os.path.join(rec["episode_dir"], "meta.json"),
                      "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=4)
        except Exception:  # noqa: BLE001
            pass

    def _end_episode(self, rec):
        for r in rec["recorders"].values():
            r.close()
        rec["index_f"].close()
        self._write_episode_meta(rec, "completed")
        total = 0
        for root, _dirs, files in os.walk(rec["episode_dir"]):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        dropped = sum(r.dropped for r in rec["recorders"].values())
        self.status.emit(tr("episode_ended_detail", frames=rec["next_frame"],
                            size=f"{total / 1e6:.1f}", dropped=dropped))


class FingerAssignWidget(QWidget):
    """左右手各 5 指 ↔ SN 下拉框组（全局互斥），配置持久化到 config/sensor_fingers.json。

    左右手两组上下排列，各占一行，避免横向挤压手指下拉框。
    """

    def __init__(self):
        super().__init__()
        self._sns = []
        self._desired = {lbl: None for lbl in _finger_labels()}  # label -> SN（None 未分配）
        self._combo = {}  # hand -> finger -> QComboBox
        self._hand_groups = []
        self._hand_box = {}    # hand -> QGroupBox（语言切换时刷新标题）
        self._finger_lbl = {}  # hand -> finger -> QLabel（语言切换时刷新文字）

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        for hand in HANDS:
            group = QGroupBox(tr("fingers_count", hand=tr(f"hand_{hand}"), n=len(FINGERS)))
            grid = QGridLayout(group)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(4)
            self._combo[hand] = {}
            self._finger_lbl[hand] = {}
            for j, finger in enumerate(FINGERS):
                lbl = QLabel(tr(f"finger_{finger}"))
                combo = QComboBox()
                combo.addItem(tr("unassigned"), None)
                combo.currentIndexChanged.connect(
                    lambda _idx, h=hand, f=finger: self._on_combo_changed(h, f))
                grid.addWidget(lbl, j, 0)
                grid.addWidget(combo, j, 1)
                self._combo[hand][finger] = combo
                self._finger_lbl[hand][finger] = lbl
            lay.addWidget(group)
            self._hand_groups.append(group)
            self._hand_box[hand] = group

        self._load_config()
        _RETRANSLATE.append(self.retranslate)

    def retranslate(self):
        """语言切换时刷新标题、手指标签与「未分配」占位项。"""
        for hand in HANDS:
            box = self._hand_box.get(hand)
            if box is not None:
                box.setTitle(tr("fingers_count", hand=tr(f"hand_{hand}"), n=len(FINGERS)))
            for finger in FINGERS:
                lbl = self._finger_lbl.get(hand, {}).get(finger)
                if lbl is not None:
                    lbl.setText(tr(f"finger_{finger}"))
        self._refresh_combos()

    # -- 配置持久化 --
    def _load_config(self):
        cfg = {}
        path = CAPTURE_CONFIG_PATH
        if not os.path.exists(path):
            path = str(_default_config_path())   # 打包版首次运行读取包内默认模板
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:  # noqa: BLE001
                cfg = {}
        if not isinstance(cfg, dict):
            return
        for hand in HANDS:
            hcfg = cfg.get(hand, {})
            if not isinstance(hcfg, dict):
                continue
            for finger in FINGERS:
                sn = hcfg.get(finger)
                if sn:
                    self._desired[f"{hand}_{finger}"] = sn

    def save_config(self):
        cfg = {"right": {}, "left": {}}
        for hand in HANDS:
            for finger in FINGERS:
                sn = self._desired.get(f"{hand}_{finger}")
                if sn:
                    cfg[hand][finger] = sn
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)   # config/ 不存在时自动创建
            with open(CAPTURE_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=4)
        except Exception:  # noqa: BLE001
            pass

    def set_sns(self, sns):
        self._sns = list(sns)
        self._refresh_combos()

    def set_enabled(self, on):
        for g in self._hand_groups:
            g.setEnabled(on)

    def labels_for(self, sns):
        """返回与 sns 等长的标签列表：SN 被分配到某手指则用 手指标签，否则用 SN 本身。

        用于「采集所有连接到的传感器」时生成数据标签——手指标定仅作标签，
        不再限制采集范围（未做手指映射的已连接传感器直接以 SN 录制）。
        """
        sn_to_lbl = {sn: lbl for lbl, sn in self._desired.items() if sn}
        return [sn_to_lbl.get(sn, sn) for sn in sns]

    # -- 下拉框全局互斥 --
    def _refresh_combos(self):
        used = {sn for sn in self._desired.values() if sn}
        for hand in HANDS:
            for finger in FINGERS:
                lbl = f"{hand}_{finger}"
                combo = self._combo[hand][finger]
                cur = self._desired[lbl]
                combo.blockSignals(True)
                combo.clear()
                combo.addItem(tr("unassigned"), None)
                for sn in self._sns:
                    if sn == cur or sn not in used:
                        combo.addItem(sn, sn)
                if cur is not None and combo.findData(cur) >= 0:
                    combo.setCurrentIndex(combo.findData(cur))
                else:
                    # 已配置但设备未检测到：保留期望值（检测到后再自动匹配），下拉框暂显「未分配」
                    combo.setCurrentIndex(0)
                combo.blockSignals(False)

    def _on_combo_changed(self, hand, finger):
        lbl = f"{hand}_{finger}"
        sn = self._combo[hand][finger].currentData()
        if self._desired.get(lbl) == sn:
            return
        self._desired[lbl] = sn
        self._refresh_combos()
        self.save_config()

    def import_config(self, path):
        """从配置文件导入手指↔SN 映射并自动匹配下拉框。

        文件格式与 config/sensor_fingers.json 一致：
            {"right": {"thumb": "SN", "index": ...}, "left": {"thumb": "SN", ...}}
        返回 (是否成功, 说明文本)。
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:  # noqa: BLE001
            return False, tr("cfg_read_fail", e=e)
        if not isinstance(cfg, dict):
            return False, tr("cfg_format_err")

        # 先清空现有映射，确保导入结果完全由 JSON 决定，避免旧配置残留
        for lbl in self._desired:
            self._desired[lbl] = None

        applied = 0
        for hand in HANDS:
            hcfg = cfg.get(hand)
            if not isinstance(hcfg, dict):
                continue
            for finger in FINGERS:
                sn = hcfg.get(finger)
                if sn:
                    self._desired[f"{hand}_{finger}"] = str(sn)
                    applied += 1
        self._refresh_combos()
        self.save_config()

        detected = set(self._sns)
        matched = sum(1 for sn in self._desired.values() if sn and sn in detected)
        msg = tr("cfg_imported", applied=applied, matched=matched)
        if applied > matched:
            msg += tr("cfg_unmatched")
        return True, msg


# --------------------------------------------------------------------------- #
# 自绘复选框（参考 widgets/checkable_combo.py 的 _CheckColorDelegate）
# 直接 override paintEvent 用 QPainter 画勾选框与文字，完全不依赖原生指示器
# 或 QSS 的 ::indicator，保证在各平台/样式下边框与对号都稳定显示。
# --------------------------------------------------------------------------- #


class ColorCheckBox(QCheckBox):
    """自绘勾选框：文字与勾选框用同一支画笔绘制，颜色永远一致并随主题变化，
    不填充背景。"""

    _BOX = 18
    _GAP = 8

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        # 关掉原生 spacing，自绘时自行控制文字与勾选框间距
        self.setStyleSheet("QCheckBox { spacing: 0px; }")

    def _text_color(self):
        """取与当前主题文字一致的颜色：优先用调色板的 WindowText（宿主主题
        定义的文字色），取不到时按窗口背景明暗兜底。"""
        if not self.isEnabled():
            return QColor("#9A9A9A")
        c = self.palette().color(QPalette.ColorRole.WindowText)
        if c.isValid() and c.lightness() > 0:
            return c
        dark = self.palette().color(
            QPalette.ColorRole.Window).lightness() < 128
        return QColor("#F5F5F7") if dark else QColor("#1D1D1F")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        color = self._text_color()

        # 自绘勾选框：描边对齐像素网格（0.5 偏移 + 1px 线宽），
        # 避免抗锯齿把线条冲淡成灰色，保证颜色与文字一致。
        box = QRect(0, (self.height() - self._BOX) // 2, self._BOX, self._BOX)
        box_f = QRectF(box.x() + 0.5, box.y() + 0.5,
                       box.width() - 1, box.height() - 1)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1.0))
        painter.drawRoundedRect(box_f, 3.5, 3.5)
        if self.isChecked():
            painter.setPen(QPen(color, 2.2, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            x, y, w, h = box_f.x(), box_f.y(), box_f.width(), box_f.height()
            painter.drawLine(QPointF(x + w * 0.24, y + h * 0.52),
                             QPointF(x + w * 0.42, y + h * 0.70))
            painter.drawLine(QPointF(x + w * 0.42, y + h * 0.70),
                             QPointF(x + w * 0.76, y + h * 0.30))

        # 自绘文字：与勾选框使用完全相同的画笔颜色，二者永远一致
        text_rect = self.rect().adjusted(self._BOX + self._GAP, 0, 0, 0)
        painter.setFont(self.font())
        painter.setPen(QPen(color, 1.0))
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self.text(),
        )
        painter.end()
