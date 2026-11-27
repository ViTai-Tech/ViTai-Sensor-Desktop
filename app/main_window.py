from PyQt6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QLabel,
    QStatusBar,
    QStackedWidget,
)

from app.build_info import APP_VERSION, GIT_BRANCH, SDK_WHEEL
from app.widgets.device_panel import DevicePanel
from app.widgets.multi_sensor_viewer import MultiSensorViewer
from app.sensor_worker import SensorWorker
from pyvitaisdk import VTSDataType


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        # 原生系统窗口标题
        self.setWindowTitle(
            f"视触觉传感器查看器 | Version: {APP_VERSION}"
        )

        self.setMinimumSize(1100, 700)
        self.resize(1400, 850)

        # 每个传感器类别对应一个常驻的 ViewerPage（保留各自的连接状态）
        self._viewer_pages = {}

        self._setup_ui()
        self._go_home()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # =========================================================
        # 内容区：首页 + 各类别查看器页（用 QStackedWidget 切换）
        # =========================================================
        self.build_info_bar = QWidget()
        self.build_info_bar.setFixedHeight(36)

        build_info_layout = QGridLayout(self.build_info_bar)
        build_info_layout.setContentsMargins(12, 0, 12, 0)
        build_info_layout.setHorizontalSpacing(8)
        build_info_layout.setVerticalSpacing(0)

        # 左侧：应用版本
        self.version_label = QLabel(
            f"Version: {APP_VERSION}"
        )
        self.version_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft
            | Qt.AlignmentFlag.AlignVCenter
        )

        # Tooltip 中保留完整构建来源信息，方便调试。
        self.version_label.setToolTip(
            f"Version: {APP_VERSION}\n"
            f"Git branch: {GIT_BRANCH}"
        )

        # 中间：应用标题
        self.title_label = QLabel(
            "ViTai 视触觉传感器查看器"
        )
        self.title_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        # 右侧：SDK wheel
        self.sdk_wheel_label = QLabel(
            SDK_WHEEL
        )
        self.sdk_wheel_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
            | Qt.AlignmentFlag.AlignVCenter
        )
        self.sdk_wheel_label.setToolTip(
            f"SDK wheel: {SDK_WHEEL}"
        )

        # 三列布局
        build_info_layout.addWidget(
            self.version_label,
            0,
            0,
        )

        build_info_layout.addWidget(
            self.title_label,
            0,
            1,
        )

        build_info_layout.addWidget(
            self.sdk_wheel_label,
            0,
            2,
        )

        # 三列等宽。
        #
        # 即使 SDK_WHEEL 比 Version 文本长很多，
        # 中间标题仍然保持在窗口的几何中心。
        build_info_layout.setColumnStretch(0, 1)
        build_info_layout.setColumnStretch(1, 1)
        build_info_layout.setColumnStretch(2, 1)

        # 构建信息栏整体样式
        self.build_info_bar.setStyleSheet(
            """
            QWidget {
                background-color: #f5f5f5;
                border-bottom: 1px solid #cccccc;
            }

            QLabel {
                border: none;
                background: transparent;
            }
            """
        )

        # 左侧版本号样式
        self.version_label.setStyleSheet(
            """
            QLabel {
                font-size: 12px;
                color: #666666;
                border: none;
                background: transparent;
            }
            """
        )

        # 中间标题样式
        self.title_label.setStyleSheet(
            """
            QLabel {
                font-size: 15px;
                font-weight: bold;
                color: #222222;
                border: none;
                background: transparent;
            }
            """
        )

        # 右侧 SDK wheel 样式
        self.sdk_wheel_label.setStyleSheet(
            """
            QLabel {
                font-size: 12px;
                color: #666666;
                border: none;
                background: transparent;
            }
            """
        )

        main_layout.addWidget(
            self.build_info_bar
        )

        # =========================================================
        # 顶部 - 设备控制栏
        # =========================================================
        self.device_panel = DevicePanel()
        main_layout.addWidget(
            self.device_panel
        )

        sep_top = QWidget()
        sep_top.setFixedHeight(1)
        sep_top.setStyleSheet(
            "background-color: #cccccc;"
        )
        main_layout.addWidget(
            sep_top
        )

        # =========================================================
        # 中部 - 多传感器滚动显示区
        # =========================================================
        self.multi_viewer = MultiSensorViewer()
        main_layout.addWidget(
            self.multi_viewer,
            1,
        )

        # =========================================================
        # 状态栏
        # =========================================================
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        self.status_label = QLabel("就绪")
        self.ts_label = QLabel("时间戳: --")

        self.build_info_label = QLabel(
            f"Git: {GIT_BRANCH} | SDK: {SDK_WHEEL}"
        )
        self.build_info_label.setObjectName("BuildInfoLabel")
        self.build_info_label.setToolTip(
            f"Git branch: {GIT_BRANCH}\n"
            f"SDK wheel: {SDK_WHEEL}"
        )

        self.status_bar.addWidget(self.status_label)
        self.status_bar.addPermanentWidget(self.build_info_label)
        self.status_bar.addPermanentWidget(self.ts_label)

    # ------------------------------------------------------------------ #
    # 导航
    # ------------------------------------------------------------------ #
    def _go_home(self):
        # 有正在进行的采集时，先询问是否保存；
        # 用户取消则留在当前页面，不做任何改动。
        for page in self._viewer_pages.values():
            try:
                if not page.confirm_leave_capture():
                    return
            except Exception:
                pass
        # 先关掉所有出流，释放相机，否则首页扫描不到被占用的设备
        self._release_devices()
        self.stack.setCurrentWidget(self.home_page)
        self.status_label.setText("就绪")
        # 返回首页时重新扫描一次设备
        self.home_page.refresh_devices()

    def _release_devices(self):
        for page in self._viewer_pages.values():
            try:
                page.release_devices()
            except Exception:
                pass

    def _streaming_sns(self):
        sns = []
        for page in self._viewer_pages.values():
            try:
                sns.extend(page.streaming_sns())
            except Exception:
                pass
        return sns

    def _open_category(self, cat_id):
        page = self._viewer_pages.get(cat_id)
        if page is None:
            page = ViewerPage(cat_id)
            page.back_requested.connect(self._go_home)
            page.status_changed.connect(self.status_label.setText)
            page.timestamp_changed.connect(self.ts_label.setText)
            page.transient_message.connect(
                lambda m, t=2000: self.status_bar.showMessage(m, t)
            )
            self._viewer_pages[cat_id] = page
            self.stack.addWidget(page)

        self.stack.setCurrentWidget(page)
        # 进入页面时立即刷新一次设备列表
        page.on_shown()

    def closeEvent(self, event):
        for page in self._viewer_pages.values():
            try:
                page.shutdown()
            except Exception:
                pass
        event.accept()
