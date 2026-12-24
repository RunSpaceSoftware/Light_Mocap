"""Visual theme for the Light Mocap GUI (pure Qt, software rendered).

One place for the colour palette, typography, generated control icons and the
Qt stylesheet.  No image assets are shipped: the few small control glyphs
(combo chevron, spin arrows, checkbox tick) are painted once into the user's
temporary directory and referenced by the stylesheet.

Colours are sRGB hex.  Sizes are pixels.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

# ---- palette ---------------------------------------------------------------
BG = "#0b0e14"            # window background
BG_DEEP = "#080b10"       # inset areas: inputs, video, logs
SURFACE = "#141a24"       # cards / panels
SURFACE_ALT = "#19212d"   # nested cards, tab hover
SURFACE_RAISED = "#202938"  # buttons, menus, selected tab
BORDER = "#283242"
BORDER_SOFT = "#212b39"
BORDER_STRONG = "#38475b"
TEXT = "#e7edf5"
TEXT_BRIGHT = "#f5f8fc"
TEXT_MUTED = "#93a2b6"
TEXT_FAINT = "#617086"
ACCENT = "#5b8def"
ACCENT_HOVER = "#7aa2f5"
ACCENT_PRESSED = "#4776cc"
ACCENT_DARK = "#1d2c47"   # selected tab / soft accent fill
TEAL = "#2dd4bf"
SUCCESS = "#41c77a"
WARNING = "#e6a23c"
DANGER = "#ef6a67"

FONT_FAMILY = "Segoe UI"
FONT_SIZE = 13
MONO_FAMILY = "Consolas"


def _icon_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "lightmocap_theme"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _draw_icon(path: Path, kind: str, color: str = TEXT_MUTED) -> None:
    """Paint a 16x16 control glyph (chevron / arrow / tick), transparent bg."""
    img = QImage(16, 16, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(color))
        pen.setWidthF(1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        if kind == "chevron":
            pts = [QPointF(4, 6), QPointF(8, 10), QPointF(12, 6)]
        elif kind == "up":
            pts = [QPointF(4, 10), QPointF(8, 6), QPointF(12, 10)]
        elif kind == "down":
            pts = [QPointF(4, 6), QPointF(8, 10), QPointF(12, 6)]
        elif kind == "check":
            pen.setWidthF(2.1)
            p.setPen(pen)
            pts = [QPointF(3.5, 8.5), QPointF(6.5, 11.5), QPointF(12.5, 4.5)]
        else:  # pragma: no cover - programming error
            raise ValueError(kind)
        p.drawPolyline(QPolygonF(pts))
    finally:
        p.end()
    img.save(str(path))


def ensure_icons() -> dict[str, str]:
    """Create (once) the small control glyphs; return forward-slash paths."""
    d = _icon_dir()
    out: dict[str, str] = {}
    for kind in ("chevron", "up", "down", "check"):
        path = d / f"{kind}.png"
        if not path.is_file():
            _draw_icon(path, kind)
        out[kind] = path.as_posix()
    return out


class LogoMark(QWidget):
    """Rounded gradient tile with a tiny skeleton glyph (the app mark)."""

    def __init__(self, size: int = 36, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, ev):  # noqa: N802
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w, h = self.width(), self.height()
            grad = QLinearGradient(0, 0, w, h)
            grad.setColorAt(0.0, QColor(ACCENT))
            grad.setColorAt(1.0, QColor(TEAL))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(grad)
            p.drawRoundedRect(1, 1, w - 2, h - 2, 10, 10)
            # minimal front-facing skeleton: head, spine, arms, legs
            pen = QPen(QColor("#ffffff"))
            pen.setWidthF(max(1.4, w / 20.0))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            cx = w / 2.0
            p.drawEllipse(QPointF(cx, h * 0.27), w * 0.075, w * 0.075)
            p.drawLine(QPointF(cx, h * 0.39), QPointF(cx, h * 0.64))
            p.drawLine(QPointF(w * 0.27, h * 0.49), QPointF(w * 0.73, h * 0.49))
            p.drawLine(QPointF(cx, h * 0.64), QPointF(w * 0.32, h * 0.84))
            p.drawLine(QPointF(cx, h * 0.64), QPointF(w * 0.68, h * 0.84))
        finally:
            p.end()


def make_card(parent: QWidget | None = None) -> QFrame:
    """A flat, bordered surface.  Children should be transparent."""
    card = QFrame(parent)
    card.setProperty("card", True)
    return card


def section_title(text: str, subtitle: str = "") -> QWidget:
    """Small heading used inside cards (title + optional muted subtitle)."""
    holder = QWidget()
    lay = QVBoxLayout(holder)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(1)
    title = QLabel(text)
    title.setObjectName("sectionTitle")
    lay.addWidget(title)
    if subtitle:
        sub = QLabel(subtitle)
        sub.setObjectName("sectionSubtitle")
        lay.addWidget(sub)
    return holder


def overline(text: str) -> QLabel:
    """Uppercase mini-heading for groups of controls."""
    lab = QLabel(text.upper())
    lab.setObjectName("overline")
    return lab


def stylesheet() -> str:
    """The full application stylesheet (applied to the main window)."""
    icons = ensure_icons()
    chevron = icons["chevron"]
    up = icons["up"]
    down = icons["down"]
    check = icons["check"]
    return f"""
    QWidget {{
        font-family: "{FONT_FAMILY}";
        font-size: {FONT_SIZE}px;
        color: {TEXT};
    }}
    QMainWindow, QDialog {{ background: {BG}; }}
    QWidget#rootCentral {{ background: {BG}; }}
    QLabel {{ background: transparent; }}

    /* ---- top application bar ------------------------------------------ */
    QFrame#appBar {{
        background: {SURFACE};
        border: none;
        border-bottom: 1px solid {BORDER};
    }}
    QLabel#appTitle {{ font-size: 19px; font-weight: 700; color: {TEXT_BRIGHT}; }}
    QLabel#appSubtitle {{ font-size: 11px; color: {TEXT_MUTED}; }}
    QLabel#versionBadge {{
        background: {SURFACE_ALT};
        border: 1px solid {BORDER_STRONG};
        border-radius: 8px;
        padding: 1px 7px;
        color: {TEXT_MUTED};
        font-size: 11px;
    }}
    QLabel#clipTitle {{ font-size: 14px; font-weight: 600; color: {TEXT_BRIGHT}; }}

    /* ---- cards and section headings ----------------------------------- */
    QFrame[card="true"] {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
    }}
    QLabel#sectionTitle {{ font-size: 14px; font-weight: 600; color: {TEXT_BRIGHT}; }}
    QLabel#sectionSubtitle {{ font-size: 11px; color: {TEXT_MUTED}; }}
    QLabel#overline {{
        font-size: 10px;
        font-weight: 700;
        color: {TEXT_FAINT};
        padding-top: 2px;
    }}
    QLabel[formLabel="true"] {{ color: {TEXT_MUTED}; }}
    QLabel[metric="true"] {{ color: {TEXT_BRIGHT}; font-weight: 500; }}
    QLabel#pathLabel {{ color: {TEXT_MUTED}; }}
    QLabel#subtleText {{ color: {TEXT_MUTED}; font-size: 11px; }}

    /* ---- group boxes (Settings card + nested Advanced) ---------------- */
    QGroupBox {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: 10px;
        margin-top: 14px;
        padding-top: 12px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 6px;
        color: {TEXT_BRIGHT};
    }}
    QGroupBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 4px;
        border: 1px solid {BORDER_STRONG};
        background: {BG_DEEP};
    }}
    QGroupBox::indicator:checked {{
        background: {ACCENT};
        border-color: {ACCENT};
        image: url({check});
    }}
    QGroupBox#advancedBox {{
        background: {SURFACE_ALT};
        border-color: {BORDER_SOFT};
        margin-top: 10px;
    }}

    /* ---- buttons ------------------------------------------------------- */
    QPushButton {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER_STRONG};
        border-radius: 7px;
        padding: 6px 13px;
        min-height: 18px;
        color: {TEXT};
        font-weight: 500;
    }}
    QPushButton:hover {{ background: #283449; border-color: #4b5e7a; }}
    QPushButton:pressed {{ background: #182131; }}
    QPushButton:disabled {{
        color: {TEXT_FAINT};
        background: {SURFACE_ALT};
        border-color: {BORDER};
    }}
    QPushButton#primary {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {ACCENT_HOVER}, stop:1 {ACCENT_PRESSED});
        border: 1px solid {ACCENT_HOVER};
        color: #ffffff;
        font-weight: 600;
        padding: 7px 18px;
    }}
    QPushButton#primary:hover {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 #8cb2f8, stop:1 {ACCENT});
        border-color: #a3c0fa;
    }}
    QPushButton#primary:pressed {{ background: {ACCENT_PRESSED}; }}
    QPushButton#primary:disabled {{
        background: #26344a;
        border-color: #354761;
        color: #7c8ba3;
    }}
    QPushButton#danger {{
        background: #2a1d24;
        border-color: #5b353e;
        color: #f2a4a1;
    }}
    QPushButton#danger:hover {{ background: #3a242e; border-color: #8a4652; }}
    QPushButton#danger:disabled {{
        background: {SURFACE_ALT};
        border-color: {BORDER};
        color: {TEXT_FAINT};
    }}
    QPushButton#ghost {{
        background: transparent;
        border: 1px solid transparent;
        color: {TEXT_MUTED};
        padding: 6px 7px;
    }}
    QPushButton#ghost:hover {{ background: {SURFACE_ALT}; color: {TEXT}; }}
    /* horizontal padding kept tight: the transport row (7 buttons) sets
       the centre column's minimum width, and at 13px/10px padding the
       window minimum was 1391px on Linux font metrics - wider than a
       1366x768 laptop screen */
    QPushButton#tool {{
        padding: 5px 7px;
        min-height: 16px;
        font-size: 12px;
    }}

    /* ---- text inputs, combo boxes, spin boxes -------------------------- */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: {BG_DEEP};
        border: 1px solid {BORDER};
        border-radius: 6px;
        padding: 5px 8px;
        min-height: 18px;
        selection-background-color: {ACCENT};
        selection-color: #ffffff;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border-color: {ACCENT};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color: {TEXT_FAINT};
        background: {SURFACE_ALT};
    }}
    QComboBox {{
        padding-right: 26px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}
    QComboBox::down-arrow {{
        image: url({chevron});
        width: 10px;
        height: 10px;
    }}
    QComboBox QAbstractItemView {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER_STRONG};
        border-radius: 6px;
        padding: 4px;
        selection-background-color: {ACCENT};
        selection-color: #ffffff;
        outline: none;
    }}
    QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 20px;
        background: {SURFACE_RAISED};
        border-left: 1px solid {BORDER};
        border-top-right-radius: 5px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 20px;
        background: {SURFACE_RAISED};
        border-left: 1px solid {BORDER};
        border-bottom-right-radius: 5px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background: #2b3950;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url({up});
        width: 9px;
        height: 9px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url({down});
        width: 9px;
        height: 9px;
    }}

    /* ---- check boxes and sliders --------------------------------------- */
    QCheckBox {{
        spacing: 7px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {BORDER_STRONG};
        background: {BG_DEEP};
    }}
    QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}
    QCheckBox::indicator:checked {{
        background: {ACCENT};
        border-color: {ACCENT};
        image: url({check});
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        background: {BORDER};
        border-radius: 2px;
    }}
    QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        background: {TEXT_BRIGHT};
        border: 2px solid {ACCENT};
        width: 13px;
        height: 13px;
        margin: -6px 0;
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{ background: {ACCENT_HOVER}; }}

    /* ---- tabs ---------------------------------------------------------- */
    QTabWidget::pane {{
        border: 1px solid {BORDER};
        border-radius: 10px;
        background: {SURFACE};
        top: -1px;
    }}
    QTabBar {{ background: transparent; }}
    QTabBar::tab {{
        background: transparent;
        color: {TEXT_MUTED};
        padding: 8px 11px;
        margin: 0 2px;
        border: none;
        border-radius: 7px;
        font-weight: 500;
    }}
    QTabBar::tab:hover {{ color: {TEXT}; background: {SURFACE_ALT}; }}
    QTabBar::tab:selected {{
        color: #cfdefb;
        background: {ACCENT_DARK};
        font-weight: 600;
    }}

    /* ---- lists, tables, logs ------------------------------------------- */
    QPlainTextEdit, QListWidget, QTableWidget {{
        background: {BG_DEEP};
        border: 1px solid {BORDER};
        border-radius: 8px;
        padding: 4px;
        selection-background-color: {ACCENT};
        selection-color: #ffffff;
    }}
    QListWidget::item {{ padding: 5px 6px; border-radius: 4px; }}
    QListWidget::item:hover {{ background: {SURFACE_ALT}; }}
    QListWidget::item:selected {{ background: #223352; color: #dbe7fb; }}
    QTableWidget {{
        gridline-color: {BORDER};
        alternate-background-color: {SURFACE_ALT};
    }}
    QHeaderView::section {{
        background: {SURFACE_ALT};
        color: {TEXT_MUTED};
        border: none;
        border-right: 1px solid {BORDER};
        border-bottom: 1px solid {BORDER};
        padding: 6px 8px;
        font-weight: 600;
    }}
    QTableCornerButton::section {{ background: {SURFACE_ALT}; border: none; }}
    QListWidget#warnList {{ border-color: #4a3a27; }}
    QListWidget#problemList {{ border-color: #4a2c34; }}

    /* ---- scroll areas and scroll bars ---------------------------------- */
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: #354357;
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{ background: #4a5b73; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: #354357;
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{ background: #4a5b73; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

    /* ---- progress, status bar, menus, tooltips ------------------------- */
    QProgressBar {{
        background: {BG_DEEP};
        border: 1px solid {BORDER};
        border-radius: 6px;
        text-align: center;
        color: {TEXT_MUTED};
    }}
    QProgressBar::chunk {{
        background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                    stop:0 {ACCENT_PRESSED}, stop:1 {ACCENT_HOVER});
        border-radius: 5px;
    }}
    QStatusBar {{
        background: {SURFACE};
        border-top: 1px solid {BORDER};
        color: {TEXT_MUTED};
    }}
    QStatusBar::item {{ border: none; }}
    QStatusBar QLabel {{ color: {TEXT_MUTED}; padding: 0 4px; }}
    QMenuBar {{
        background: {SURFACE};
        border-bottom: 1px solid {BORDER};
        color: {TEXT_MUTED};
    }}
    QMenuBar::item {{ background: transparent; padding: 5px 10px; }}
    QMenuBar::item:selected {{
        background: {SURFACE_RAISED};
        color: {TEXT};
        border-radius: 5px;
    }}
    QMenu {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER_STRONG};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{ padding: 6px 24px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {ACCENT}; color: #ffffff; }}
    QToolTip {{
        background: {SURFACE_RAISED};
        color: {TEXT};
        border: 1px solid {BORDER_STRONG};
        border-radius: 5px;
        padding: 5px 7px;
    }}
    QSplitter::handle {{ background: {BORDER}; }}
    QSplitter::handle:horizontal {{ width: 3px; margin: 3px 0; }}
    QSplitter::handle:hover {{ background: {ACCENT}; }}
    """
