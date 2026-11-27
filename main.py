import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QFont, QColor, QPalette

from app.main_window import MainWindow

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


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    _apply_dark_palette(app)

    font = QFont("Segoe UI" if sys.platform == "win32" else "Noto Sans", 10)
    app.setFont(font)
    app.setStyleSheet(load_stylesheet())

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
