"""Linux 下用 V4L2 ioctl 读取 UVC 相机参数（duvc-ctl 的 Linux 替代）。

只依赖标准库 fcntl/struct，不需要 v4l-utils；仅 Linux 可用，其它平台
fcntl 不可用，read_params 直接返回 None。设备路径直接使用 SDK 返回的
device_path（Linux 下为 /dev/videoN 或 /dev/v4l/by-path/...）。
"""
import math
import os
import struct

try:
    import fcntl
except ImportError:  # 非 Linux 平台
    fcntl = None

# ---- V4L2 ioctl 编码，与 linux/videodev2.h 的 _IOWR('V', 27, ...) 一致 ----
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = 8
_IOC_SIZESHIFT = 16
_IOC_DIRSHIFT = 30
_IOC_READ_WRITE = 3

# struct v4l2_control { __u32 id; __s32 value; }，共 8 字节
_CTRL_FMT = "=Ii"
_VIDIOC_G_CTRL = (
    (_IOC_READ_WRITE << _IOC_DIRSHIFT)
    | (8 << _IOC_SIZESHIFT)
    | (ord("V") << _IOC_TYPESHIFT)
    | (27 << _IOC_NRSHIFT)
)

# UVC 标准控制项 ID（linux/videodev2.h）
VID_CTRLS = (
    ("brightness", 0x00980900),   # V4L2_CID_BRIGHTNESS
    ("contrast", 0x00980901),     # V4L2_CID_CONTRAST
    ("saturation", 0x00980902),   # V4L2_CID_SATURATION
    ("hue", 0x00980903),          # V4L2_CID_HUE
    ("sharpness", 0x0098091B),    # V4L2_CID_SHARPNESS
    ("gamma", 0x00980910),        # V4L2_CID_GAMMA
    ("white_balance", 0x0098091A),  # V4L2_CID_WHITE_BALANCE_TEMPERATURE
    ("backlight", 0x0098091C),    # V4L2_CID_BACKLIGHT_COMPENSATION
    ("gain", 0x00980913),         # V4L2_CID_GAIN
)

_CID_AUTO_WHITE_BALANCE = 0x0098090C   # 0/1，1 表示自动白平衡开启
_CID_POWER_LINE_FREQUENCY = 0x00980918  # 0 关闭 / 1 50Hz / 2 60Hz
_CID_EXPOSURE_AUTO = 0x009A0901        # 0 自动 / 1 手动 / 2 快门优先 / 3 光圈优先
_CID_EXPOSURE_ABSOLUTE = 0x009A0902    # UVC 绝对曝光，单位 100µs
_CID_EXPOSURE = 0x00980911             # 曝光值（驱动单位），兜底


def _get_ctrl(fd, cid):
    """读一个控制项，驱动不支持时返回 None。"""
    try:
        out = fcntl.ioctl(fd, _VIDIOC_G_CTRL, struct.pack(_CTRL_FMT, cid, 0))
    except OSError:
        return None
    return struct.unpack(_CTRL_FMT, out)[1]


def read_params(device_path):
    """读取一个 V4L2 设备的相机参数；非 Linux 或设备打不开时返回 None。"""
    if fcntl is None or not device_path:
        return None
    try:
        fd = os.open(device_path, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        params = {}
        for key, cid in VID_CTRLS:
            value = _get_ctrl(fd, cid)
            params[key] = "--" if value is None else value

        auto_wb = _get_ctrl(fd, _CID_AUTO_WHITE_BALANCE)
        if auto_wb is None:
            params["auto_white_balance"] = "读取失败"
        else:
            params["auto_white_balance"] = "开启" if auto_wb else "关闭"

        exposure = _get_ctrl(fd, _CID_EXPOSURE_ABSOLUTE)
        if exposure is None:
            # V4L2_CID_EXPOSURE 是驱动自定义单位，无法换算，原样展示
            exposure = _get_ctrl(fd, _CID_EXPOSURE)
            params["exposure"] = "--" if exposure is None else exposure
        else:
            # Windows duvc-ctl 的曝光是 log2(秒)（-4 = 1/16 秒）；
            # UVC 绝对曝光单位是 100µs，换算到同一单位以便两平台一致。
            seconds = exposure * 100 / 1_000_000.0
            params["exposure"] = (
                "--" if exposure <= 0 else int(round(math.log2(seconds)))
            )

        auto_exposure = _get_ctrl(fd, _CID_EXPOSURE_AUTO)
        if auto_exposure is None:
            params["auto_exposure"] = "读取失败"
        else:
            # v4l2_exposure_auto_type: 0 自动 / 1 手动 / 2 快门优先 / 3 光圈优先
            params["auto_exposure"] = {
                0: "开启", 1: "关闭", 2: "开启", 3: "开启"
            }.get(auto_exposure, f"未知({auto_exposure})")

        plf = _get_ctrl(fd, _CID_POWER_LINE_FREQUENCY)
        if plf is None:
            params["power_line_frequency"] = "读取失败"
        else:
            params["power_line_frequency"] = {
                1: "50Hz", 2: "60Hz"
            }.get(plf, "关闭")
        return params
    finally:
        os.close(fd)
