import faulthandler
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication


def _enable_crash_dump():
    """段错误等原生崩溃时把所有线程堆栈写入 crash 日志，便于现场排查。

    打包版写到 exe 同级目录，源码运行写到项目根目录；
    文件打不开时退化到 stderr。
    """
    try:
        base = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent
        )
        stream = open(base / "vitai_viewer_crash.log", "a", encoding="utf-8")
        faulthandler.enable(file=stream, all_threads=True)
        _enable_crash_dump._stream = stream  # 保持文件句柄存活
    except OSError:
        faulthandler.enable(all_threads=True)


class _StartupConsole:
    """Windows 打包版启动时弹出的 cmd 读秒窗口，并通过标记文件接收结果。"""

    def __init__(self, pid: int):
        temp_dir = Path(tempfile.gettempdir())
        self.ok_file = temp_dir / f"vitai_launcher_{pid}.ok"
        self.fail_file = temp_dir / f"vitai_launcher_{pid}.fail"
        self.bat_file = temp_dir / f"vitai_launcher_{pid}.bat"

    def start(self):
        batch = f"""@echo off
title ViTaiViewer 启动中
set "OK={self.ok_file}"
set "FAIL={self.fail_file}"
set /a n=0
:loop
set /a n+=1
echo 正在启动 ViTaiViewer，已等待 %n% 秒...
if %n% GTR 180 (
    echo 启动超时，已等待超过 180 秒。
    echo 程序可能未能正常启动。
    pause
    exit /b 2
)
if exist "%OK%" (
    echo 启动成功。
    ping -n 2 127.0.0.1 >nul 2>&1
    exit /b 0
)
if exist "%FAIL%" (
    echo.
    echo 启动失败，原因如下：
    echo ----------------------------------------
    type "%FAIL%"
    echo ----------------------------------------
    echo.
    pause
    exit /b 1
)
ping -n 2 127.0.0.1 >nul 2>&1
goto :loop
"""
        # 中文 Windows 的 cmd 默认使用 GBK，写 GBK 可避免中文乱码。
        self.bat_file.write_text(batch, encoding="gbk")
        subprocess.Popen(
            ["cmd.exe", "/c", str(self.bat_file)],
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )

    def notify_success(self):
        try:
            self.ok_file.write_text("ok", encoding="utf-8")
        except OSError:
            pass

    def notify_failure(self, reason: str):
        try:
            self.fail_file.write_text(
                reason,
                encoding="gbk",
                errors="replace",
            )
        except OSError:
            pass


def _start_startup_console():
    """仅在 Windows 打包版中启动外部 cmd 读秒窗口。"""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return None
    try:
        launcher = _StartupConsole(os.getpid())
        launcher.start()
        return launcher
    except Exception:
        return None


STYLES_PATH = Path(__file__).resolve().parent / "app" / "styles.qss"


def load_stylesheet() -> str:
    text = STYLES_PATH.read_text(encoding="utf-8")
    # Qt QSS 的 url() 需要绝对路径（且用正斜杠），否则打包/cwd 变化后箭头图会丢
    arrow = (STYLES_PATH.parent / "icons" / "combo_down_arrow.png").resolve()
    arrow_url = arrow.as_posix()
    return text.replace(
        "url(app/icons/combo_down_arrow.png)",
        f"url({arrow_url})",
    )


def _apply_dark_palette(app: QApplication):
    palette = QPalette()
    bg = QColor("#0a0f1a")
    panel = QColor("#0f172a")
    text = QColor("#e2e8f0")
    muted = QColor("#94a3b8")
    accent = QColor("#0e7490")
    highlight_text = QColor("#ffffff")

    palette.setColor(QPalette.ColorRole.Window, bg)
    palette.setColor(QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Base, panel)
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#121a2b"))
    palette.setColor(QPalette.ColorRole.Text, text)
    palette.setColor(QPalette.ColorRole.Button, QColor("#152238"))
    palette.setColor(QPalette.ColorRole.ButtonText, text)
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#67e8f9"))
    palette.setColor(QPalette.ColorRole.Highlight, accent)
    palette.setColor(QPalette.ColorRole.HighlightedText, highlight_text)
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#121a2b"))
    palette.setColor(QPalette.ColorRole.ToolTipText, text)
    palette.setColor(QPalette.ColorRole.PlaceholderText, muted)
    palette.setColor(QPalette.ColorRole.Link, QColor("#22d3ee"))
    app.setPalette(palette)


def _create_app_font() -> QFont:
    """统一界面字体：Windows 优先微软雅黑，其他平台使用系统中文无衬线字体。"""
    if sys.platform == "win32":
        candidates = ["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", "SimHei"]
    else:
        candidates = [
            "PingFang SC",
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            "WenQuanYi Micro Hei",
            "Noto Sans",
            "Sans Serif",
        ]

    font = QFont(candidates[0], 10)
    font.setFamilies(candidates)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def main():
    launcher = _start_startup_console()
    try:
        _enable_crash_dump()
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        app.setFont(_create_app_font())
        _apply_dark_palette(app)
        app.setStyleSheet(load_stylesheet())

        from app.main_window import MainWindow

        window = MainWindow()
        window.show()

        if launcher is not None:
            launcher.notify_success()
    except BaseException:
        if launcher is not None:
            launcher.notify_failure(traceback.format_exc())
        raise

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
