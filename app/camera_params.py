"""连接传感器时读取并保存的相机参数，按 SN 一一对应。

Windows 由 duvc-ctl（DirectShow）读取，Linux 由 V4L2 ioctl 读取；
放大查看窗口从此处取数，自动曝光、自动白平衡按勾选状态展示。
"""

_PROC_PARAMS = {}


# 与放大窗口右侧面板一一对应的展示字段（顺序即显示顺序）
PROC_ROWS = (
    ("brightness", "亮度(B)"),
    ("contrast", "对比度(C)"),
    ("hue", "色调(H)"),
    ("saturation", "饱和度(S)"),
    ("sharpness", "清晰度(P)"),
    ("gamma", "伽玛(G)"),
    ("white_balance", "白平衡(U)"),
    ("auto_white_balance", "自动白平衡"),
    ("backlight", "逆光对比(B)"),
    ("gain", "增益(G)"),
    ("exposure", "曝光(E)"),
    ("auto_exposure", "自动曝光"),
    ("power_line_frequency", "防闪烁(电力线频率)"),
)


def save(sn, params):
    """保存一个 SN 的相机参数；params 为 {key: value} 字典。"""
    if sn:
        _PROC_PARAMS[str(sn)] = dict(params or {})


def get(sn):
    """读取一个 SN 的相机参数，未保存过返回空字典。"""
    return dict(_PROC_PARAMS.get(str(sn), {}))


def clear():
    """清空全部已保存的参数（断连时调用）。"""
    _PROC_PARAMS.clear()


def state_text(sn, key):
    """返回某个开关类参数（自动曝光/自动白平衡）保存的状态文本。"""
    state = get(sn).get(key, "")
    return state or "未保存"


def auto_exposure_text(sn):
    """供自动曝光行展示：返回保存的自动曝光状态文本。"""
    return state_text(sn, "auto_exposure")
