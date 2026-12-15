"""WARPED_IMG 分割 mask 叠加（ONNX / YOLO seg）。

处理流程与 test4_new1.py 一致：letterbox 预处理 -> ONNX 分割推理 -> NMS + proto 上采样 ->
scale_masks 映射回原图 -> mask 取反并只保留上半区 -> 半透明着色叠加；
随后用检测模型在同一份 letterbox 输入上推理，检测框反向映射回原图并用红色细线画出。

单张图接入（GUI 调用）：
    from app.warped_img_mask import overlay_warped_img
    overlay = overlay_warped_img(bgr_img)

批量脚本：
    python -m app.warped_img_mask

模型路径优先级：函数参数 > 环境变量 VITAI_WARPED_MASK_MODEL > DEFAULT_ONNX_PATH。
检测模型按分割模型配对（DET_MODEL_BY_SEG_MODEL）：目前只有拇指 thumb_index.onnx 配
thumb_dete.onnx，index_finger 等不画框；也可用参数 det_onnx_path 或环境变量
VITAI_WARPED_DET_MODEL 显式指定，文件缺失或加载失败时只跳过画框，不影响分割叠加。
仅启用 WTUVL 叠加时才需要 onnxruntime(-gpu) / torch / ultralytics；缺失时
overlay_warped_img 会回退原图，不影响程序启动。
"""

import ctypes
import glob
import os
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

# 模型随仓库放在 app/onnx 下；打包后资源位于 _MEIPASS/app/onnx
if getattr(sys, "frozen", False):
    MODEL_DIR = Path(getattr(sys, "_MEIPASS")) / "app" / "onnx"
else:
    MODEL_DIR = Path(__file__).resolve().parent / "onnx"

INDEX_FINGER_MODEL = MODEL_DIR / "index_finger.onnx"
THUMB_INDEX_MODEL = MODEL_DIR / "thumb_index.onnx"
THUMB_DETE_MODEL = MODEL_DIR / "thumb_dete.onnx"  # 检测模型（test4 的 best.onnx）
DEFAULT_ONNX_PATH = str(INDEX_FINGER_MODEL)  # 与 test4.md 的 index_finger_seg 对应
MODEL_PATH_ENV = "VITAI_WARPED_MASK_MODEL"  # 可指向 thumb_index.onnx 等其它模型

DEFAULT_DET_ONNX_PATH = str(THUMB_DETE_MODEL)  # 与分割模型配套的检测模型
DET_MODEL_PATH_ENV = "VITAI_WARPED_DET_MODEL"
# 分割模型 -> 配套检测模型：目前只有拇指训练了检测模型，食指等不画框
DET_MODEL_BY_SEG_MODEL = {
    "thumb_index.onnx": DEFAULT_DET_ONNX_PATH,
}

IMGSZ = 640
STRIDE = 32
CONF_THRESH = 0.25
IOU_THRESH = 0.5
COLOR_BGR = (0, 255, 0)
ALPHA = 0.4

DET_BOX_SCALE = 0.96         # 检测框以中心放大：半宽 = 原宽 × 0.96（整体约 1.92 倍，即 1.6 倍基础上再大 20%）
DET_BOX_COLOR = (0, 0, 255)  # 红色细线框
DET_BOX_THICKNESS = 1

_processors = {}          # onnx_path -> WarpedImgMaskProcessor
_unavailable_paths = set()
_PROCESSOR_LOCK = threading.Lock()   # 多传感器后台线程共享 session 缓存
_INFER_LOCK = threading.Lock()       # 串行推理，避免并发占用 CPU/GPU


def _preload_cuda12_libs():
    """预载 pip 安装的 nvidia CUDA12 运行库，使 onnxruntime CUDA EP 可用。"""
    import site

    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        for lib in glob.glob(os.path.join(sp, "nvidia", "*", "lib", "*.so*")):
            if ".so" in os.path.basename(lib):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def preprocess(img, imgsz=IMGSZ, stride=STRIDE):
    """与 ultralytics LetterBox(auto=True) 一致的 letterbox 预处理（dynamic ONNX 最小矩形模式）。

    返回 (input_tensor, r, pad_left, pad_top)：r 为缩放比，pad_left/pad_top 为左侧/顶部填充，
    用于把网络输入尺度的检测框反向映射回原图。
    """
    h0, w0 = img.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    w, h = max(round(w0 * r), 1), max(round(h0 * r), 1)
    img_resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    # auto：填充只需凑齐 stride 的倍数（如 320x240 -> 输入 480x640，无灰边）
    dw, dh = (imgsz - w) % stride, (imgsz - h) % stride
    dw, dh = dw / 2, dh / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    img_input = cv2.copyMakeBorder(
        img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    img_input = img_input[..., ::-1].astype(np.float32) / 255.0  # BGR -> RGB
    img_input = np.ascontiguousarray(img_input.transpose(2, 0, 1)[None])  # HWC -> BCHW
    return img_input, r, left, top


def postprocess(outputs, shape, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH):
    """NMS + process_mask(upsample=True) + 按框裁剪。shape 为实际网络输入 (H, W)。"""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from ultralytics.utils.nms import non_max_suppression  # type: ignore[import-not-found]

    output0, proto = outputs
    output0 = torch.from_numpy(output0).float()
    proto = torch.from_numpy(proto[0]).float()  # (mask_dim, mh, mw)
    mask_dim, mh, mw = proto.shape
    nc = output0.shape[1] - 4 - mask_dim

    # 与 ultralytics 检测后处理相同的 NMS（conf 0.25 / iou 0.5，即 predict 默认值）
    pred = non_max_suppression(output0, conf_thres=conf_thresh, iou_thres=iou_thresh, nc=nc)[0]
    if pred.shape[0] == 0:
        return None

    boxes = pred[:, :4]          # xyxy，网络输入尺度
    coeffs = pred[:, 6:]         # mask 系数
    masks = (coeffs @ proto.view(mask_dim, -1)).view(-1, mh, mw)  # (N, mh, mw)
    masks = F.interpolate(masks[None], shape, mode="bilinear")[0]  # (N, H, W) 输入尺寸
    masks = (masks > 0).to(torch.uint8)  # 与 sigmoid > 0.5 等价

    # crop_mask：框外像素清零
    h, w = shape
    x1, y1, x2, y2 = (
        boxes[:, 0:1, None],
        boxes[:, 1:2, None],
        boxes[:, 2:3, None],
        boxes[:, 3:4, None],
    )
    cols = torch.arange(w)[None, None, :]
    rows = torch.arange(h)[None, :, None]
    masks *= ((cols >= x1) & (cols < x2)).to(torch.uint8)
    masks *= ((rows >= y1) & (rows < y2)).to(torch.uint8)
    return masks.numpy()  # (N, H, W) uint8


def det_postprocess(output, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH):
    """检测模型后处理：NMS，返回 xyxy（网络输入尺度）；无检出返回 None。"""
    import torch  # type: ignore[import-not-found]
    from ultralytics.utils.nms import non_max_suppression  # type: ignore[import-not-found]

    pred = torch.from_numpy(output)
    if pred.shape[1] > pred.shape[2]:  # (bs, anchors, 84) -> (bs, 84, anchors)
        pred = pred.transpose(1, 2)
    pred = pred.float()
    nc = pred.shape[1] - 4
    pred = non_max_suppression(pred, conf_thres=conf_thresh, iou_thres=iou_thresh, nc=nc)[0]
    if pred.shape[0] == 0:
        return None
    return pred[:, :4].numpy()  # (N, 4) xyxy，网络输入尺度


def _resolve_model_path(onnx_path=None):
    path = onnx_path or os.environ.get(MODEL_PATH_ENV) or DEFAULT_ONNX_PATH
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"分割模型不存在: {path}，请设置环境变量 {MODEL_PATH_ENV} 指向 best.onnx"
        )
    return path


def _resolve_det_model_path(det_onnx_path=None, seg_onnx_path=None):
    """按分割模型配对检测模型：只有拇指有检测模型，其余返回 None（只跳过画框）。

    优先级：函数参数 > 环境变量 VITAI_WARPED_DET_MODEL > 按分割模型自动配对。
    """
    path = det_onnx_path or os.environ.get(DET_MODEL_PATH_ENV)
    if path is None and seg_onnx_path:
        path = DET_MODEL_BY_SEG_MODEL.get(os.path.basename(seg_onnx_path))
    return path if path and os.path.isfile(path) else None


def draw_det_boxes(overlay, boxes):
    """围绕框中心放大 DET_BOX_SCALE 后画红色细线框（逻辑同 test2/test4）。

    boxes 为原图坐标下的 (N, 4) xyxy；overlay 原地修改并返回。
    """
    if overlay is None or boxes is None:
        return overlay
    try:
        for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float32).reshape(-1, 4).tolist():
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            half_bw, half_bh = (x2 - x1) * DET_BOX_SCALE, (y2 - y1) * DET_BOX_SCALE
            p1 = (int(cx - half_bw), int(cy - half_bh))  # 放大后左上角
            p2 = (int(cx + half_bw), int(cy + half_bh))  # 放大后右下角
            cv2.rectangle(overlay, p1, p2, DET_BOX_COLOR, DET_BOX_THICKNESS)
    except Exception:
        pass
    return overlay


def _make_session(onnx_path):
    _preload_cuda12_libs()
    import onnxruntime as ort

    if "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]

    try:
        session = ort.InferenceSession(onnx_path, providers=providers)
    except Exception:
        if providers[0] != "CPUExecutionProvider":
            session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        else:
            raise
    return session, session.get_inputs()[0].name


class WarpedImgMaskProcessor:
    """复用 ONNX session 的分割叠加处理器，线程内顺序调用即可。"""

    def __init__(
        self,
        onnx_path=None,
        imgsz=IMGSZ,
        conf_thresh=CONF_THRESH,
        iou_thresh=IOU_THRESH,
        color_bgr=COLOR_BGR,
        alpha=ALPHA,
        det_onnx_path=None,
    ):
        self.onnx_path = _resolve_model_path(onnx_path)
        self.det_onnx_path = _resolve_det_model_path(det_onnx_path, self.onnx_path)
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.color_bgr = tuple(color_bgr)
        self.alpha = float(alpha)
        self.session, self.input_name = _make_session(self.onnx_path)
        # 检测模型懒加载：只有真正要画框时才建立 session
        self._det_session = None
        self._det_input_name = None
        self._det_loaded = False

    def _ensure_det_session(self):
        """懒加载检测模型；文件缺失或加载失败返回 False，只跳过画框。"""
        if self._det_loaded:
            return self._det_session is not None
        self._det_loaded = True
        if not self.det_onnx_path:
            return False
        try:
            self._det_session, self._det_input_name = _make_session(self.det_onnx_path)
        except Exception as exc:
            print(f"[warped_img_mask] 检测模型不可用，跳过检测框: {exc}")
            self._det_session = None
        return self._det_session is not None

    def detect_boxes(self, input_tensor, r, pad_left, pad_top, w0, h0):
        """检测模型推理并把 letterbox 逆变换回原图，返回 (N, 4) xyxy 或 None。"""
        if not self._ensure_det_session():
            return None
        output = self._det_session.run(None, {self._det_input_name: input_tensor})[0]
        boxes = det_postprocess(output, self.conf_thresh, self.iou_thresh)
        if boxes is None:
            return None
        # letterbox 逆变换：去掉填充并除以缩放比，映射回原图坐标
        boxes = boxes.copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_left) / r, 0, w0 - 1)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_top) / r, 0, h0 - 1)
        return boxes

    def draw_det_boxes(self, overlay, boxes):
        """围绕框中心放大 DET_BOX_SCALE 后画红色细线框（逻辑同 test2/test4）。"""
        return draw_det_boxes(overlay, boxes)

    def generate_mask_overlay_boxes(self, img):
        """返回 (mask_inv, overlay, boxes)；无目标时 mask_inv 为 None，boxes 为 None。"""
        if img is None:
            return None, None, None
        if not isinstance(img, np.ndarray):
            img = np.asarray(img)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim != 3 or img.shape[2] != 3:
            return None, img, None
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        h0, w0 = img.shape[:2]
        input_tensor, r, pad_left, pad_top = preprocess(img, self.imgsz)
        in_h, in_w = input_tensor.shape[2:]  # dynamic 模型的实际输入尺寸（stride 倍数）
        outputs = self.session.run(None, {self.input_name: input_tensor})
        masks = postprocess(outputs, (in_h, in_w), self.conf_thresh, self.iou_thresh)
        if masks is None:
            return None, img.copy(), None

        # 与 YOLO 官方一致：scale_masks 去掉 letterbox 填充后缩放到原图尺寸
        import torch  # type: ignore[import-not-found]
        from ultralytics.utils import ops  # type: ignore[import-not-found]

        masks_up = ops.scale_masks(torch.from_numpy(masks)[None].float(), (h0, w0))[0].numpy()
        mask_all = np.zeros((h0, w0), dtype=np.uint8)
        for m in masks_up:
            mask_all[m > 0.5] = 255
        if not mask_all.any():
            return None, img.copy(), None

        mask_inv = cv2.bitwise_not(mask_all)
        mask_inv[h0 // 2:, :] = 0

        color_mask = np.zeros_like(img)
        color_mask[mask_inv == 255] = self.color_bgr
        overlay = cv2.addWeighted(img, 1, color_mask, self.alpha, 0)

        # 检测模型复用同一份 letterbox 输入，叠加红色细线检测框
        boxes = self.detect_boxes(input_tensor, r, pad_left, pad_top, w0, h0)
        draw_det_boxes(overlay, boxes)
        return mask_inv, overlay, boxes

    def generate_mask_and_overlay(self, img):
        """返回 (mask_inv, overlay)；无目标时 mask_inv 为 None，overlay 为原图。"""
        mask_inv, overlay, _ = self.generate_mask_overlay_boxes(img)
        return mask_inv, overlay

    def process(self, img):
        """返回叠加后的 BGR 图（无目标 / 异常输入时返回原图）。"""
        with _INFER_LOCK:
            _, overlay = self.generate_mask_and_overlay(img)
        return overlay if overlay is not None else img


def get_processor(onnx_path=None):
    """按模型路径共享处理器；模型或依赖不可用时返回 None（每个路径只提示一次）。"""
    with _PROCESSOR_LOCK:
        try:
            path = _resolve_model_path(onnx_path)
        except Exception as exc:
            key = str(onnx_path or os.environ.get(MODEL_PATH_ENV) or DEFAULT_ONNX_PATH)
            if key not in _unavailable_paths:
                _unavailable_paths.add(key)
                print(f"[warped_img_mask] 分割模型不可用，WTUVL 原图不做叠加: {exc}")
            return None

        processor = _processors.get(path)
        if processor is not None:
            return processor
        try:
            processor = WarpedImgMaskProcessor(onnx_path=path)
        except Exception as exc:
            if path not in _unavailable_paths:
                _unavailable_paths.add(path)
                print(f"[warped_img_mask] 分割模型不可用，WTUVL 原图不做叠加: {exc}")
            return None
        _processors[path] = processor
        return processor


def overlay_warped_img(img, onnx_path=None):
    """单帧叠加入口：模型不可用时直接返回原图，保证显示链路不中断。"""
    processor = get_processor(onnx_path=onnx_path)
    if processor is None:
        return img
    return processor.process(img)


def generate_warped_mask(img, onnx_path=None):
    """只计算一次遮层（uint8，0/255），供后续帧复用。"""
    processor = get_processor(onnx_path=onnx_path)
    if processor is None:
        return None
    mask_inv, _ = processor.generate_mask_and_overlay(img)
    return mask_inv


def generate_warped_mask_and_boxes(img, onnx_path=None):
    """一次推理同时返回 (mask_inv, boxes)，检测框供后续帧用 draw_det_boxes 重画。

    模型不可用或无目标时返回 (None, None)。
    """
    processor = get_processor(onnx_path=onnx_path)
    if processor is None:
        return None, None
    mask_inv, _, boxes = processor.generate_mask_overlay_boxes(img)
    return mask_inv, boxes


def apply_warped_mask(img, mask_inv, color_bgr=COLOR_BGR, alpha=ALPHA, boxes=None):
    """把已算好的遮层（可选检测框）叠加到当前帧，不再做任何推理。"""
    if img is None or mask_inv is None:
        return img
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return img
    try:
        mask = np.asarray(mask_inv)
        if mask.ndim == 3:
            mask = mask[..., 0]
        h, w = img.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        color_mask = np.zeros_like(img)
        color_mask[mask > 0] = color_bgr
        overlay = cv2.addWeighted(img, 1, color_mask, alpha, 0)
        return draw_det_boxes(overlay, boxes)
    except Exception:
        return img


def _imread_unicode(path):
    """cv2.imread 在 Windows 下读不了中文路径，改用 imdecode。"""
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:
        return None


def _imwrite_unicode(path, img):
    """cv2.imwrite 在 Windows 下写不了中文路径，改用 imencode + tofile。"""
    try:
        ext = os.path.splitext(path)[1] or ".png"
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    # ==================== 配置区 ====================
    onnx_path = DEFAULT_ONNX_PATH
    det_onnx_path = None  # None = 按分割模型自动配对（只有拇指配了检测模型）
    img_dir = "/home/vitai/图片/first_frames食指/index_finger/images/val"
    out_dir = "./invert_mask_top_onnx"
    overlay_dir = "./overlay_img_onnx"
    # ===========================================

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    try:
        processor = WarpedImgMaskProcessor(onnx_path=onnx_path, det_onnx_path=det_onnx_path)
    except Exception as exc:
        raise SystemExit(f"无法加载分割模型 {onnx_path}: {exc}") from exc

    if processor.det_onnx_path:
        print(f"检测模型：{processor.det_onnx_path}")
    else:
        print(f"该分割模型没有配套检测模型，只输出 mask 叠加：{processor.onnx_path}")

    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        img = _imread_unicode(os.path.join(img_dir, fname))
        if img is None:
            continue

        mask_inv, overlay = processor.generate_mask_and_overlay(img)
        if mask_inv is None:
            print(f"{fname} 无mask，跳过")
            continue

        save_name = os.path.splitext(fname)[0] + ".png"
        _imwrite_unicode(os.path.join(out_dir, save_name), mask_inv)
        _imwrite_unicode(os.path.join(overlay_dir, save_name), overlay)

    print(f"✅ 纯mask输出目录：{out_dir}")
    print(f"✅ 原图叠加mask+检测框输出目录：{overlay_dir}")
