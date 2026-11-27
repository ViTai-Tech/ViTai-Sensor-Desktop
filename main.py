import faulthandler
import sys
from pathlib import Path

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import QApplication

from app.main_window import MainWindow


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
    _enable_crash_dump()
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(_create_app_font())
    _apply_dark_palette(app)
    app.setStyleSheet(load_stylesheet())

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
