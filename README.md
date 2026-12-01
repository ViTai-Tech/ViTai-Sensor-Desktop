# ViTai Sensor Viewer

ViTai 视触觉传感器桌面查看器，基于 PyQt6 构建，支持实时查看传感器图像数据、力数据及滑动检测状态。

## Features

- 设备扫描与自动发现（USB）
- 实时多通道图像预览（矫正图、深度图、标记点图）
- 六维力（Fx/Fy/Fz/Mx/My/Mz）实时曲线图
- 滑动状态检测
- 传感器校准
- 自定义 ONNX 权重加载（按传感器 SN 匹配）
- 多模态数据录制保存（图像 / 深度 / 力 / 滑移等 12 类，按 episode 分段落盘）
- 跨平台支持（Linux / Windows）

## Requirements

- Python 3.10+
- Linux x86_64 或 Windows x86_64
- ViTai 视触觉传感器硬件

## Quick Start

### 源码运行

```bash
# 1. 安装 SDK
pip install wheel/pyvitaisdk*-py3-none-linux_x86_64.whl
# Windows:
# pip install wheel/pyvitaisdk*-py3-none-win_amd64.whl

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行
python main.py
```

### 打包

将当前平台要使用的 SDK 放入 `wheel/`，每次只保留一个匹配的 wheel。支持 `pyvitaisdk-*`、`pyvitaisdk4bc-*` 和 `bcvts_gel-*`；Windows 使用 `win_amd64`，Linux 使用 `linux_x86_64`。构建会安装并内置所选 SDK，生成的程序无需外部 wheel。切换 SDK 时建议使用独立的构建环境。

```bash
python build.py
```

打包后的可执行文件在 `dist/` 目录下。

## 使用步骤

![screenshot](1.1.0_image.png)

操作顺序按界面按钮编号执行：

**③ 权重目录（可选）** — 点击「权重目录」，选择包含自定义权重文件的目录。程序会按传感器 SN 自动匹配对应的 ONNX 权重。

```
BC_20260529_mini/
├── WTUVL2141X2600004/
│   ├── WTUVL2141X2600004.onnx.enc
│   └── normalization_params.json
└── WTUVL2141X2600003/
    └── ...
```

**① 连接** — 从序列号下拉框中选择传感器，点击「连接」。连接成功后自动开始采集，无需再点击「开始」。

**② 开始（停止后恢复）** — 如果按了「停止」，可点击「开始」重新采集，**无需重新连接**。

## 数据保存

进入任意传感器类别页面后，右侧常驻「数据采集」面板负责录制与落盘，与顶部「连接 / 开始 / 停止」按钮互不冲突。

### 使用步骤

1. 连接设备并开始出流（顶部选择 SN → 「连接」）；灵巧手可先点击「导入配置 [可选]」指定手指与 SN 的对应关系。
2. **存储设置** — 在「保存文件夹」输入框粘贴路径，或点击「浏览…」选择目录。
3. **保存数据类型** — 勾选需要落盘的数据（默认勾选 `CALIBRATE_IMG`、`WARPED_IMG`），点击「全选」可一次选齐全部 12 类。
4. **任务录制** — 点击「开始保存」录制一个 episode，点击「停止保存」结束并写盘。同一文件夹下多次录制会自动编号 `episode_0`、`episode_1` …
5. 也可按 `q` / `Esc` 停止；返回首页时会询问「保存并退出」或「丢弃并退出」，选择丢弃会删除当前未完成的 episode。

落盘固定为 30fps；每 9000 帧（约 5 分钟）自动分段为 `segment_XXXXXX.*`，各类型按帧号对齐。`frames_index.csv` 记录逐帧时间戳，用于多传感器对齐。

### 保存数据类型

| 类型 | 文件格式 | 说明 |
|------|---------|------|
| `CALIBRATE_IMG` | `calibrate.png` | 静态标定图，保存在传感器目录根部 |
| `RAW_IMG` / `WARPED_IMG` / `DIFF_IMG` / `MARKER_IMG` | `.mp4` | 图像按帧写入 mp4（mp4v 编码） |
| `DEPTH_MAP` | `.npy` | float32 原始深度（含基线） |
| `MARKER_ORIGIN_VECTOR` / `MARKER_CURRENT_VECTOR` / `MARKER_OFFSET_VECTOR` / `XYZ_VECTOR` / `FORCE6D_VECTOR` | `.npy` | 向量数据 |
| `SLIP_STATE` | `.npy` | 滑移状态；1=CONTACT 2=INCIPIENT_SLIP 3=PARTIAL_SLIP 4=COMPLETE_SLIP 5=NO_OBJ 6=STEADY_HOLD，-1 表示本帧不可用 |

### 保存目录结构

```text
<保存文件夹>/                        ← 面板中选择的目录
└── episode_0/                      ← 每次「开始保存」自动递增
    ├── frames_index.csv            ← 逐帧时间轴：frame, wall_time, <SN>_ms ...
    ├── meta.json                   ← 任务 / 传感器 / 分段清单
    └── <SN>/                       ← 每台传感器一个目录
        ├── calibrate.png           ← 勾选 CALIBRATE_IMG 时保存
        ├── warped_img/segment_000000.mp4
        ├── raw_img/segment_000000.mp4
        ├── diff_img/segment_000000.mp4
        ├── marker_img/segment_000000.mp4
        ├── depth_map/segment_000000.npy
        ├── marker_origin_vector/segment_000000.npy
        ├── marker_current_vector/segment_000000.npy
        ├── marker_offset_vector/segment_000000.npy
        ├── xyz_vector/segment_000000.npy
        ├── force6d_vector/segment_000000.npy
        └── slip_state/segment_000000.npy
```

仅勾选的类型才会生成对应目录 / 文件；无力模型的传感器不会生成 `force6d_vector/`，滑移检测不可用时不会生成 `slip_state/`。

灵巧手手指↔SN 映射保存在 `capture_client/config/sensor_fingers.json`。

## Project Structure

```text
ViTai-Sensor-Desktop/
├── main.py                     # 程序入口
├── build.py                    # 选择并安装 SDK、生成构建信息、调用 PyInstaller 打包
├── requirements.txt            # Python 依赖（含 PyInstaller）
├── ViTaiViewer.spec            # 构建生成的 PyInstaller 配置
├── app/
│   ├── __init__.py
│   ├── styles.qss              # 全局样式
│   ├── build_info.py           # 自动生成的版本、分支及所选 SDK 信息
│   ├── sdk.py                  # SDK 适配层，统一 pyvitaisdk / bcvts_gel 导入
│   ├── main_window.py          # 主窗口、页面导航及信号连接
│   ├── sensor_categories.py    # 传感器类别定义
│   ├── sensor_worker.py        # 传感器采集线程及力模型加载
│   ├── capture_engine.py       # 数据录制引擎：episode 分段写盘、中英文案
│   ├── capture_client/         # 录制数据根目录（可由 VITAI_DATA_DIR 覆盖）
│   │   ├── data/               # 未指定保存文件夹时的默认录制输出
│   │   └── config/
│   │       └── sensor_fingers.json # 灵巧手手指↔SN 映射
│   └── widgets/
│       ├── __init__.py
│       ├── home_page.py        # 首页：设备扫描与类别选择
│       ├── viewer_page.py      # 查看器页面：布局、生命周期与录制退出确认
│       ├── device_panel.py     # 设备控制、权重目录选择及配置保存
│       ├── capture_config.py   # 右侧数据采集面板：存储设置、类型勾选、开始/停止保存
│       ├── checkable_combo.py  # 支持多选的设备下拉框
│       ├── multi_sensor_viewer.py # 多传感器图像布局
│       ├── image_viewer.py     # 单传感器图像显示
│       ├── data_panel.py       # 力数据曲线及滑动状态
│       ├── depth_3d_view.py    # 深度图 3D 显示
│       └── point_cloud_view.py # 点云显示
├── wheel/                      # SDK 安装包，每个平台只保留一个待构建的 wheel
│                               # 支持 pyvitaisdk-*、pyvitaisdk4bc-*、bcvts_gel-*
├── build/                      # PyInstaller 构建中间文件（构建时生成）
├── dist/                       # 打包输出目录（构建时生成）
│   ├── ViTaiViewer.exe         # Windows 可执行程序；Linux 输出为 ViTaiViewer
│   └── settings.json           # exe 运行并保存设置时生成，记录权重目录
├── README.md                   # 中文说明
├── README_en.md                # 英文说明
└── 1.1.0_image.png             # 界面截图
```

源码运行时，`settings.json` 保存在项目根目录；打包后运行时，保存在可执行文件同目录。力模型放在用户选择的外部权重目录中。

## Troubleshooting

| 问题 | 解决方案 |
|------|---------|
| 传感器未识别 | 确认 USB 已连接，点击「刷新」按钮 |
| 打包报错 `appdirs` | 已处理，确保 `build.py` 中包含 `--hidden-import appdirs` |
| 打包后 numpy 版本冲突 | 确保 numpy < 2.0，pyvitaisdk 依赖 `numpy<=1.26.4` |
| 打包后运行慢 | 建议关闭 Defender 实时防护，因为防护开启的话，每个 DLL/PYD 从临时目录加载时都会被扫描，这会显著拖慢启动 |

## License

Internal use.
